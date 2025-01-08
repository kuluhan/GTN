from supernet_modules.layers import *
import json
import torch.nn.functional as F

def proxyless_base(net_config=None, n_classes=1000, bn_param=(0.1, 1e-3), dropout_rate=0):
    assert net_config is not None, 'Please input a network config'
    net_config_path = download_url(net_config)
    net_config_json = json.load(open(net_config_path, 'r'))

    net_config_json['classifier']['out_features'] = n_classes
    net_config_json['classifier']['dropout_rate'] = dropout_rate
    net = NormalNet.build_from_config(net_config_json)
    net.set_bn_param(momentum=bn_param[0], eps=bn_param[1])

    return net


class MobileInvertedResidualBlock(MyModule):
    def __init__(self, mobile_inverted_conv, shortcut):
        super(MobileInvertedResidualBlock, self).__init__()

        self.mobile_inverted_conv = mobile_inverted_conv
        self.shortcut = shortcut

    def forward(self, x):
        if self.mobile_inverted_conv.is_zero_layer():
            res = x
        elif self.shortcut is None or self.shortcut.is_zero_layer():
            res = self.mobile_inverted_conv(x)
        else:
            conv_x = self.mobile_inverted_conv(x)
            skip_x = self.shortcut(x)
            res = skip_x + conv_x
        return res

    @property
    def module_str(self):
        return '(%s, %s)' % (
            self.mobile_inverted_conv.module_str, self.shortcut.module_str if self.shortcut is not None else None
        )

    @property
    def config(self):
        if self.mobile_inverted_conv is not None:
            return {
                'name': MobileInvertedResidualBlock.__name__,
                'mobile_inverted_conv': self.mobile_inverted_conv.config,
                'shortcut': self.shortcut.config if self.shortcut is not None else None,
            }
        else:
            return None

    @staticmethod
    def build_from_config(config):
        mobile_inverted_conv = set_layer_from_config(config['mobile_inverted_conv'])
        shortcut = set_layer_from_config(config['shortcut'])
        return MobileInvertedResidualBlock(mobile_inverted_conv, shortcut)

    def get_flops(self, x):
        flops1, conv_x = self.mobile_inverted_conv.get_flops(x)
        if self.shortcut:
            flops2, _ = self.shortcut.get_flops(x)
        else:
            flops2 = 0

        return flops1 + flops2, self.forward(x)


class NormalNet(MyNetwork):

    def __init__(self, first_conv, blocks, feature_mix_layer, classifier, layer_from=1):
        super(NormalNet, self).__init__()

        self.first_conv = first_conv
        self.blocks = nn.ModuleList(blocks)
        self.feature_mix_layer = feature_mix_layer
        self.global_avg_pooling = nn.AdaptiveAvgPool2d(1)
        self.classifier = classifier
   
    def forward(self, x, forward_from=1, out_feature=False):
        out_fmaps = [None]
        if forward_from == 1:
            x = self.first_conv(x)
        
        for idx, block in enumerate(self.blocks):
            if idx >= forward_from - 1:
                x = block(x)
                out_fmaps.append(x)

        x = self.feature_mix_layer(x)
        if len(x.shape) > 2:
            x = self.global_avg_pooling(x)
        x = x.view(x.size(0), -1)  # flatten
        out_fmaps[0] = x
        x = self.classifier(x)
        if out_feature:
            return x, out_fmaps
        else:
            return x

    @property
    def module_str(self):
        _str = ''
        for block in self.blocks:
            _str += block.unit_str + '\n'
        return _str

    @property
    def config(self):
        return {
            'name': NormalNet.__name__,
            'bn': self.get_bn_param(),
            'first_conv': self.first_conv.config,
            'blocks': [{'seq': [elem.config for elem in block.children()]} if isinstance(block, nn.Sequential) else block.config for block in self.blocks],
            'feature_mix_layer': self.feature_mix_layer.config,
            'classifier': self.classifier.config,
            }
       
    @staticmethod
    def build_from_config(config):
        first_conv = set_layer_from_config(config['first_conv'])
        feature_mix_layer = set_layer_from_config(config['feature_mix_layer'])
        classifier = set_layer_from_config(config['classifier'])
        blocks = []
        for block_config in config['blocks']:
            if 'seq' in block_config:
                cell = []
                for seq_config in block_config['seq']:
                    cell.append(MobileInvertedResidualBlock.build_from_config(seq_config))
                blocks.append(nn.Sequential(*cell))
            else:
                blocks.append(MobileInvertedResidualBlock.build_from_config(block_config))
        net = NormalNet(first_conv, blocks, feature_mix_layer, classifier)
        if 'bn' in config:
            if config['bn'] is not None:
                net.set_bn_param(**config['bn'])
        else:
            net.set_bn_param(momentum=0.1, eps=1e-3)
        return net

    def get_flops(self, x):
        flop, x = self.first_conv.get_flops(x)

        for block in self.blocks:
            delta_flop, x = block.get_flops(x)
            flop += delta_flop

        delta_flop, x = self.feature_mix_layer.get_flops(x)
        flop += delta_flop

        x = self.global_avg_pooling(x)
        x = x.view(x.size(0), -1)  # flatten

        delta_flop, x = self.classifier.get_flops(x)
        flop += delta_flop
        return flop, x