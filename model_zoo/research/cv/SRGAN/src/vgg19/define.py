import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.train.serialization import load_checkpoint,load_param_into_net
from mindspore import Tensor
import mindspore.common.dtype as mstype
import numpy as np
class VGG(nn.Cell):
    def __init__(self, features):
        super(VGG, self).__init__()
        self.features = features

    def construct(self, x):
        x = self.features(x)
        return x

def make_layers(cfg, batch_norm=False):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2, pad_mode='valid')]
        else:
            conv2d = nn.Conv2d(in_channels=in_channels, out_channels=v, kernel_size=3, pad_mode='pad', padding=1, has_bias=True)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(num_features=v, momentum=0.9), nn.ReLU()]
            else:
                layers += [conv2d, nn.ReLU()]
            in_channels = v
    return nn.SequentialCell([*layers])


cfg = {
    '11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    '13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    '16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512],
    '19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512]
}


def vgg19():
    """VGG 19-layer model (configuration "19")
        model pre-trained on ImageNet
    """
    model = VGG(make_layers(cfg['19']))
    param_dict = load_checkpoint("/data/pre-models/vgg19/vgg19.ckpt")
    load_param_into_net(model, param_dict)
    return model

if __name__ == '__main__':
    shuru=Tensor(np.ones((16,3,96,96)),mstype.float32)
    vgg=vgg19()
    x=vgg(shuru)
    print(x)

