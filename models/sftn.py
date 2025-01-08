import torch
import torch.nn as nn
import torch.nn.functional as F

import random
import sys
import copy
from utils import init_model
from supernet_modules.projector import *

class sftn_teacher(nn.Module):
    """ Attach student branch to teacher network for training"""
    def __init__(self, teacher, opt, net, src_shapes, target_shapes):
        super(sftn_teacher, self).__init__()
        self.device = teacher.device
        self.teacher = teacher
        self.teacher_arch = opt.teacher
        self.student_arch = net
        temp_config_list = opt.student_config_path

        '''
        if self.teacher_arch == 'efficientnet-b0':
            for param in self.teacher.parameters():
                param.requires_grad = False
        '''
        print(src_shapes)
        print(target_shapes)
                
        if isinstance(net, list):
            self.student_branch1 = []
            self.student_branch2 = []
            self.student_branch3 = []
            self.projector1 = []
            self.projector2 = []
            self.projector3 = []
            for idx, n in enumerate(net):
                opt.student_config_path = temp_config_list[idx]
                self.student_branch1.append(init_model(opt, n, layer_from=2).to(self.device))
                self.student_branch2.append(init_model(opt, n, layer_from=3).to(self.device))
                if len(target_shapes[idx]) > 3:
                    self.student_branch3.append(init_model(opt, n, layer_from=4).to(self.device))
                else:
                    self.student_branch3.append(None)

                self.projector1.append(Projector(start_sz=src_shapes[0][-1], start_ch=src_shapes[0][1], end_sz=target_shapes[idx][1][-1], end_ch=target_shapes[idx][1][1]))
                self.projector2.append(Projector(start_sz=src_shapes[1][-1], start_ch=src_shapes[1][1], end_sz=target_shapes[idx][2][-1], end_ch=target_shapes[idx][2][1]))
                if len(target_shapes[idx]) > 3:
                    self.projector3.append(Projector(start_sz=src_shapes[2][-1], start_ch=src_shapes[2][1], end_sz=target_shapes[idx][3][-1], end_ch=target_shapes[idx][3][1]))
                else:
                    self.projector3.append(None)

            self.student_branch1 = nn.ModuleList(self.student_branch1)
            self.student_branch2 = nn.ModuleList(self.student_branch2)
            self.student_branch3 = nn.ModuleList(self.student_branch3)
            self.projector1 = nn.ModuleList(self.projector1)
            self.projector2 = nn.ModuleList(self.projector2)
            self.projector3 = nn.ModuleList(self.projector3)
        
        else:
            self.student_branch1 = init_model(opt, net, layer_from=2).to(self.device)
            self.student_branch2 = init_model(opt, net, layer_from=3).to(self.device)  

            self.projector1 = Projector(start_sz=src_shapes[0][-1], start_ch=src_shapes[0][1], end_sz=target_shapes[1][-1], end_ch=target_shapes[1][1]) if self.teacher_arch != 'mlp' else nn.Identity()
            self.projector2 = Projector(start_sz=src_shapes[1][-1], start_ch=src_shapes[1][1], end_sz=target_shapes[2][-1], end_ch=target_shapes[2][1]) if self.teacher_arch != 'mlp' else nn.Identity()
            
            if (len(target_shapes) > 3) and (self.student_arch != 'resnet8'):
                self.student_branch3 = init_model(opt, net, layer_from=4).to(self.device)
                self.projector3 = Projector(start_sz=src_shapes[2][-1], start_ch=src_shapes[2][1], end_sz=target_shapes[3][-1], end_ch=target_shapes[3][1])


    def forward(self, x, out_feature=True):        
        # efficientnet qn: do I need to add head to each branch?
        if 'efficientnet' in self.teacher_arch:
            output = self.teacher.forward(x, num_blocks = 4, out_feature=True)
            teacher_out = output[0]  
        else:
            teacher_out, output = self.teacher(x, out_feature = True)

        out1 = output[1]
        out2 = output[2]
        if len(output) >= 4:
            out3 = output[3]


        if isinstance(self.student_arch, list):
            choose_idx1 = choose_idx2 = choose_idx3 = random.randint(0,len(self.projector1)-1)
            
            out1 = self.projector1[choose_idx1](out1)
            out2 = self.projector2[choose_idx2](out2)
                
            if self.student_arch[choose_idx1] != 'efficientnet-b0':
                branch1_out = self.student_branch1[choose_idx1].forward(out1, forward_from=2)
            else:
                branch1_out = self.student_branch1[choose_idx1].forward(out1, num_blocks=4, forward_from=2)

            if self.student_arch[choose_idx2] != 'efficientnet-b0':
                branch2_out = self.student_branch2[choose_idx2].forward(out2, forward_from=3)
                
            else:
                branch2_out = self.student_branch2[choose_idx2].forward(out2, num_blocks=4, forward_from=3)
            out_list = [teacher_out, branch1_out, branch2_out]

            if self.projector3[choose_idx3]:
                out3 = self.projector3[choose_idx3](out3)
                if self.student_arch[choose_idx3] != 'efficientnet-b0':
                    branch3_out = self.student_branch3[choose_idx3].forward(out3, forward_from=4)
                else:
                    branch3_out = self.student_branch3[choose_idx3].forward(out3, num_blocks=4, forward_from=4)
                out_list.append(branch3_out)
        else:
            out1 = self.projector1(out1)
            out2 = self.projector2(out2)
                
            branch1_out = self.student_branch1.forward(x=out1, forward_from=2)
            branch2_out = self.student_branch2.forward(x=out2, forward_from=3)
            out_list = [teacher_out, branch1_out, branch2_out]

            if len(output) >= 4 and hasattr(self, 'student_branch3') and self.student_arch != 'resnet8':
                out3 = self.projector3(out3)
                branch3_out = self.student_branch3.forward(x=out3, forward_from=4)
                out_list.append(branch3_out)

        if out_feature:
            outputs = out_list
        else:
            outputs = teacher_out
        return outputs
    
    def binarize_coherent(self, random=False):
        self.student_branch1.reset_binary_gates(random)

        stu2_mix_edges = len(self.student_branch2.redundant_modules)

        for m, n in zip(self.student_branch2.redundant_modules, self.student_branch1.redundant_modules[-stu2_mix_edges:]):
            try:
                m.active_index[0] = n.active_index[0]
            except AttributeError:
                print(type(m), ' do not support binarize')

        if hasattr(self, 'student_branch3'):
            stu3_mix_edges = len(self.student_branch3.redundant_modules)

            for m, n in zip(self.student_branch3.redundant_modules, self.student_branch1.redundant_modules[-stu3_mix_edges:]):
                try:
                    m.active_index[0] = n.active_index[0]
                except AttributeError:
                    print(type(m), ' do not support binarize')

    def binarize(self, random=False):
        self.student_branch1.reset_binary_gates(random)
        self.student_branch2.reset_binary_gates(random)

        if hasattr(self, 'student_branch3'):
            self.student_branch3.reset_binary_gates(random)


    def unused_modules_off(self):
        self.student_branch1.unused_modules_off()
        self.student_branch2.unused_modules_off()

        if hasattr(self, 'student_branch3'):
            self.student_branch3.unused_modules_off()

    def unused_modules_back(self):
        self.student_branch1.unused_modules_back()
        self.student_branch2.unused_modules_back()

        if hasattr(self, 'student_branch3'):
            self.student_branch3.unused_modules_back()

    def set_arch_param_grad(self):
        self.student_branch1.set_arch_param_grad()
        self.student_branch2.set_arch_param_grad()
        if hasattr(self, 'student_branch3'):
            self.student_branch3.set_arch_param_grad()
