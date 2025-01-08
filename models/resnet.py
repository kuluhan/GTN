# ResNet for CIFAR (32x32)
# 2019.07.24-Changed output of forward function
# Huawei Technologies Co., Ltd. <foss@huawei.com>
# taken from https://github.com/huawei-noah/Data-Efficient-Model-Compression/blob/master/DAFL/resnet.py
# for comparison with DAFL

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

class BasicBlock(nn.Module):
    expansion = 1
 
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.in_planes = in_planes
        self.planes = planes
        self.stride = stride

        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
 
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )
 
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
 
 
class Bottleneck(nn.Module):
    expansion = 4
 
    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion*planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)
 
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )
 
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
 
 
class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, layer_from=1, teacher=None):
        super(ResNet, self).__init__()
        self.in_planes = 64
 
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        if teacher is not None:
            self.teacher = teacher
        if layer_from == 1:
            self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        if layer_from <= 2:
            self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        if layer_from <= 3:
            self.in_planes = 128
            self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        if layer_from == 4:
            self.in_planes = 256
        
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512*block.expansion, num_classes)

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            print(
                "Either an invalid device or CUDA is not available. Defaulting to CPU."
            )
            self.device = torch.device("cpu")

 
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
 
    def forward(self, x, out_feature=False, forward_from=1):
        out_fmaps = [None]
        if forward_from == 1:
            x = self.conv1(x)
            x = self.bn1(x)
            out = F.relu(x)
            out = self.layer1(out)
            out_fmaps.append(out)
        else:
            out = x

        if forward_from <= 2:
            out = self.layer2(out)
            out_fmaps.append(out)
        if forward_from <= 3:
            out = self.layer3(out)
            out_fmaps.append(out)

        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1,1))
        #out_fmaps[0] = out # ADDED
        feature = out.view(out.size(0), -1)
        out_fmaps[0] = feature
        out = self.linear(feature)

        if out_feature:
            return out, out_fmaps
        else:
            return out

class ResNet8(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, layer_from=1, teacher=None):
        super(ResNet8, self).__init__()
        self.in_planes = 128
 
        self.conv1 = nn.Conv2d(3, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(128)

        if teacher is not None:
            self.teacher = teacher
            '''
            planes = {
                'resnet': {1: 3, 2: 128, 3: 256, 4: 512},
                'efficientnet': {1: 3, 2: 40, 3: 112, 4: 192}
            }
            self.softconv = nn.Conv2d(planes[self.teacher][layer_from], 128, kernel_size=1, stride=1, padding=0)
            '''
        if layer_from == 1:
            self.layer1 = self._make_layer(block, 128, num_blocks[0], stride=2)
        if layer_from <= 2: 
            self.layer2 = self._make_layer(block, 256, num_blocks[1], stride=2)
        if layer_from <= 3:
            self.in_planes = 256
            self.layer3 = self._make_layer(block, 512, num_blocks[2], stride=2)
            
        self.linear = nn.Linear(512*block.expansion, num_classes)

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            print(
                "Either an invalid device or CUDA is not available. Defaulting to CPU."
            )
            self.device = torch.device("cpu")

 
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
 
    def forward(self, x, out_feature=False, forward_from=1):
        out_fmaps = [None]
        if forward_from == 1:
            x = self.conv1(x)
            x = self.bn1(x)
            out = F.relu(x)
            out = self.layer1(out)
            out_fmaps.append(out)
        else:
            out = x
            '''
            x = self.softconv(x)
            x = self.bn1(x)
            out = F.relu(x)
            '''

        if forward_from <= 2:
            out = self.layer2(out)
            out_fmaps.append(out)
        if forward_from <= 3:
            out = self.layer3(out)
            out_fmaps.append(out)

        
        #out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1,1))
        feature = out.view(out.size(0), -1)
        out_fmaps[0] = feature
        out = self.linear(feature)

        if out_feature:
            return out, out_fmaps
        else:
            return out


def resnet8(num_classes=10, layer_from=1, teacher=None):
    return ResNet8(BasicBlock, [1,1,1], num_classes, layer_from, teacher)

def resnet18(num_classes=10, layer_from=1, teacher=None):
    return ResNet(BasicBlock, [2,2,2,2], num_classes, layer_from, teacher)

def resnet32(num_classes=10, layer_from=1, teacher=None):
    return ResNet(BasicBlock, [3,4,6,2], num_classes, layer_from, teacher)
 
def resnet34(num_classes=10, layer_from=1, teacher=None):
    return ResNet(BasicBlock, [3,4,6,3], num_classes, layer_from, teacher)
 
def resnet50(num_classes=10, layer_from=1, teacher=None):
    return ResNet(Bottleneck, [3,4,6,3], num_classes, layer_from, teacher)
 
def resnet101(num_classes=10, layer_from=1, teacher=None):
    return ResNet(Bottleneck, [3,4,23,3], num_classes, layer_from, teacher)
 
def resnet152(num_classes=10, layer_from=1, teacher=None):
    return ResNet(Bottleneck, [3,8,36,3], num_classes, layer_from, teacher)