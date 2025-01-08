import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim

from .data_utils import RESOLUTION_DICT
from .config import num_classes, num_channels
from models import resnet, normalnet, supernet, wresnet, efficientnet

def train_and_test_model(model, optimizer, train_loader, data_test, test_loader, n_epochs):
    for epc in range(n_epochs):
        model.train()
        for data, target in train_loader:
            data = data.to(model.device)
            target = target.to(model.device)
            output = model(data, out_feature=False)

            optimizer.zero_grad()
            loss = nn.CrossEntropyLoss()(output, target)
            loss.backward()
            optimizer.step()

        _ = eval_model(model, data_test, test_loader)

    return model

def kldiv( logits, targets, T=1.0, reduction='sum'):
    q = nn.functional.log_softmax(logits/T, dim=1)
    p = nn.functional.softmax(targets/T, dim=1 )
    return nn.functional.kl_div( q, p, reduction=reduction ) * (T*T)

class Hook:
    def __init__(self, module):
        self.hook = module.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        self.input_shape = input[0].shape
        self.output_shape = output.shape

    def close(self):
        self.hook.remove()

def get_feature_dims_SCKD(args, net, data_loader):
    net.eval()
    dummy_input = next(iter(data_loader))[0][:1].cuda()
    _, net_fmaps = net(dummy_input, out_feature=True)
    return net_fmaps

def get_feature_dims(args, net, data_loader):
    if isinstance(net, efficientnet.EfficientNet):
        unit_block_type=efficientnet.MBConvBlock
        net_iter = net._blocks
        block_size = len(net._blocks) // 4
        curr = block_size
    else:
        unit_block_type=nn.Sequential
        block_size = 1
        curr = 0
        net_iter = net.blocks if hasattr(net, 'blocks') else net
    
    net_f = []
    count = 0
    for block_idx, m in enumerate(net_iter.children()):
        if isinstance(m, unit_block_type) and (count == curr):
            net_f.append(Hook(m))
            curr += block_size
        if isinstance(m, unit_block_type):
            count += 1

    
    net.eval()
    dummy_input = next(iter(data_loader))[0][:1].cuda()
    _ = net(dummy_input)
    return net_f

def eval_model(net, data_test, data_test_loader):
    total_correct = 0
    avg_loss = 0.0
    net.eval()
    with torch.no_grad():
        for _, (images, labels) in enumerate(data_test_loader):
            images = images.cuda()#.to(net.device)
            labels = labels.cuda()#.to(net.device)
            output = net(images)
            if isinstance(output, tuple) or isinstance(output, list):
                output = output[0] 
            avg_loss += torch.nn.CrossEntropyLoss()(output, labels).sum()
            pred = output.data.max(1)[1]
            total_correct += pred.eq(labels.data.view_as(pred)).sum()

    avg_loss /= len(data_test)
    print('Test Avg. Loss: %f, Accuracy: %f' % (avg_loss.data.item(), float(total_correct) / len(data_test)))
    accr = round(float(total_correct) / len(data_test), 4)
    return accr
        
def init_model(opt, net, layer_from=1, teacher=None):
    if teacher is not None:
        teacher = 'efficientnet' if 'efficientnet' in teacher else 'resnet'
    if net == 'resnet32':
        net = resnet.resnet32(num_classes=num_classes[opt.dataset], layer_from=layer_from, teacher=teacher)
    elif net == 'WRN40-2':
        net = wresnet.wrn_40_2(num_classes[opt.dataset])
    elif 'efficientnet' in net:
        assert opt.dataset == 'TINY-IMAGENET'
        net = efficientnet.EfficientNet.from_pretrained(num_classes=num_classes[opt.dataset], model_name=net, in_channels=num_channels[opt.dataset], image_size=RESOLUTION_DICT[opt.dataset])
    elif net == 'isolated_normal':
        if opt.student_config_path is not None:
            with open(opt.student_config_path, 'r') as f:
                loaded_config = json.load(f)

            net = normalnet.NormalNet.build_from_config(loaded_config)
        else:
            s_net = init_model(opt, 'supernet')
            s_net.reset_binary_gates()
            net = s_net.convert_to_normal_net()
    elif net == 'supernet':
        width_stages = [64,128,256,512]
        n_cell_stages = [1,1,1,1]
        stride_stages = [1,2,2,2]
        
        conv_candidates = [ 
            '3x3_ResBlock_1','3x3_ResBlock_2','3x3_ResBlock_3','5x5_ResBlock_1','5x5_ResBlock_2',
        ]
        
        width_mult = 1.0
        bn_momentum = 0.1
        bn_eps = 1e-3
        dropout = 0
        n_classes = num_classes[opt.dataset]
        
        net = supernet.SuperNet(
            width_stages=width_stages, n_cell_stages=n_cell_stages, stride_stages=stride_stages,
            conv_candidates=conv_candidates, n_classes=n_classes, width_mult=width_mult,
            bn_param=(bn_momentum, bn_eps), dropout_rate=dropout, layer_from=layer_from,
            teacher=teacher
        )
        
    return net

def get_optimiser(net, model_name, lr):
    if (model_name == 'lenet') or (model_name=='mlp'):
        optimiser = optim.Adam(net.parameters(), lr=lr) #1e-3
    elif 'efficientnet' in model_name:
        # optimizer = optim.RMSprop(net.parameters(), lr=0.16, momentum=0.9, weight_decay=5e-6)
        # Reference: https://github.com/tensorflow/tpu/issues/421
        #optimiser = optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=1e-5) #0.01
        
        optimiser = optim.SGD([
            #{'params': net.module.teacher.parameters()},
            {'params': net.module.student_branch1.parameters()},
            {'params': net.module.student_branch2.parameters()},
            {'params': net.module.student_branch3.parameters()}
        ], lr=lr)
    else:
        # optimizer = optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
        # As specified in sftn paper
        optimiser = optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=0.0005) #0.05
        
    return optimiser
    
   