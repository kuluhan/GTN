import numpy as np
import torch.nn as nn

class DownBlock(nn.Module):
    def __init__(self, in_planes, out_planes, kernel=4,stride=2,padding=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel, stride, padding),
            nn.BatchNorm2d(out_planes),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, feat):
        return self.main(feat)

class Projector(nn.Module):
    def __init__(self, nc=None, ndf=None, start_sz=32, start_ch=64, end_sz=8, end_ch=24, head=None):
        super().__init__()
        '''
        print('target sz:', end_sz)
        print('target ch:', end_ch)
        print('start sz:', start_sz)
        print('start ch:', start_ch)
        print('=========================')
        '''
        layers = []
        # Down Blocks
        DB = DownBlock
        while start_sz > 2 * end_sz:
            #layers.append(DB(nfc[start_sz],  nfc[start_sz//2]))
            layers.append(DB(start_ch,  start_ch))
            start_sz = start_sz // 2

        if start_sz == 2 * end_sz:
            layers.append(DB(start_ch,  end_ch))
        elif start_sz == end_sz:
            layers.append(DB(start_ch,  end_ch, 3, 1, 1))
        else:
            layers.append(DB(start_ch,  end_ch, 3, 1, 1))
            layers.append(nn.AdaptiveAvgPool2d(end_sz))
        '''
        while start_sz > end_sz:
            #layers.append(DB(nfc[start_sz],  nfc[start_sz//2]))
            if start_sz == 2 * end_sz:
                layers.append(DB(start_ch,  end_ch, 3, 1, 1))
            else:
                layers.append(DB(start_ch,  start_ch))
            start_sz = start_sz // 2
        '''

        #layers.append(nn.Conv2d(nfc[end_sz], 1, 4, 1, 0, bias=False))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)
