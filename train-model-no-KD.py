import sys
import wandb
import argparse

import torch
import torch.optim as optim
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint

from utils import load_train_dataset, load_test_dataset, init_model, get_optimiser, DATA_ROOT, MODEL_ROOT

parser = argparse.ArgumentParser(description='Model Training')
parser.add_argument('--model', type=str, default='resnet34', choices=['lenet','mobilenet','resnet34','resnet32','resnet18', 'resnet8', 'efficientnet-b0','efficientnet-b4','mlp','vit','isolated_normal'])
parser.add_argument('--data', type=str, default=DATA_ROOT)
parser.add_argument('--model_dir', type=str, default=MODEL_ROOT)
parser.add_argument('--dataset', default='cifar10', type=str, help='Dataset: MNIST/ CIFAR10')
parser.add_argument('--student_config_path', type=str)
parser.add_argument('--lr', default=0.1, type=float)
parser.add_argument('--wandb', action='store_true')
parser.add_argument('--wandb_group', default='LeNet-MNIST', type=str)
parser.add_argument('--wandb_log_name', default='cifar10/accuracy:', type=str)
args = parser.parse_args()

class LitModel(pl.LightningModule):
    def __init__(self, net, args):
        super().__init__()
        self.net = net
        self.model_name = args.model
        self.dataset = args.dataset
        self.lr = args.lr

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        x, y = batch
        y_hat = self.net(x)
        loss = F.cross_entropy(y_hat, y)
        return loss

    def configure_optimizers(self):
        #optimizer = get_optimiser(self.net, self.model_name, lr=0.05) #lr=1e-3 for MLP
        optimizer = optim.SGD(self.net.parameters(), lr=self.lr, momentum=0.9, weight_decay=0.0005)
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR( optimizer, T_max=self.trainer.max_epochs)
        #lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[150,180,210], gamma=0.1)
        #lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10,20,30], gamma=0.1)
        return [optimizer], [lr_scheduler]

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.net(x)
        pred = y_hat.data.max(1)[1]
        return {'total_correct':pred.eq(y.data.view_as(pred)).sum(), 'total_sample':len(x)}

    def validation_epoch_end(self, out):
        acc = sum(d['total_correct'] for d in out) /  sum(d['total_sample'] for d in out)
        print('acc: %f' % (acc))
        try:
            torch.save({'state_dict': self.net.state_dict()}, self.trainer.log_dir + '/' + self.model_name + '_' + self.dataset + '.ckpt')
        except:
            pass
        #self.log('cifar100-resnet-supernet/teacher_accuracy', acc)
        self.log('val_accuracy', acc)
        return acc

def main():
    if args.wandb:
        logger = WandbLogger(project="sftn-supernet2", entity="fyp-team", group='vanilla_resnet32', name='1')
    else:
        logger = None

    train_bs = 128
    test_bs = 100

    # Load dataset
    train_set, train_loader = load_train_dataset(args, train_bs)
    test_set, test_loader = load_test_dataset(args, test_bs)

    # Initialize model
    net = init_model(args, args.model)
    lightning_wrapper = LitModel(net, args)

    checkpoint_callback = ModelCheckpoint(monitor="val_accuracy", mode="max", every_n_epochs=1, save_top_k=1) # To save the best performing model
    trainer = pl.Trainer(default_root_dir='checkpoints/vanilla-teachers/' + args.model + '-' + args.dataset, max_epochs=240, accelerator="gpu", devices=torch.cuda.device_count(), strategy="ddp", logger=logger, callbacks=[checkpoint_callback])
    trainer.fit(model=lightning_wrapper, train_dataloaders=train_loader, val_dataloaders=test_loader)
 
if __name__ == '__main__':
    main()

