import mindspore.nn as nn
import mindspore.common.initializer as msconinit
import mindspore.ops as ops
from mindspore import load_checkpoint, load_param_into_net
import mindspore as ms
import mindspore,numpy as np
#import mindspore.utils.model_zoo as model_zoo

__all__ = ['ResNetV1b', 'resnet50_v1s']
#'resnet18_v1b', 'resnet34_v1b', 'resnet50_v1b',
# 'resnet101_v1b', 'resnet152_v1b', 'resnet152_v1s', 'resnet101_v1s',

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}


class BasicBlockV1b(nn.Cell):#残差块，
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, dilation=2, downsample=None,
                 previous_dilation=1, norm_layer=nn.BatchNorm2d):
        super(BasicBlockV1b, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, pad_mode='pad', padding=2,
                               dilation=dilation, has_bias=False)
        self.bn1 = norm_layer(planes, momentum=0.1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, pad_mode='pad', padding=2,
                               dilation=dilation, has_bias=False)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def construct(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class BottleneckV1b(nn.Cell):#瓶颈层：普通残差单元。中间通道降低（加速计算）后提升，不改变通道数，不进行下采样，使用空洞卷积
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, dilation=2, downsample=None,
                 previous_dilation=1, norm_layer=nn.BatchNorm2d):
        super(BottleneckV1b, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, has_bias=False)
        self.bn1 = norm_layer(planes, momentum=0.1)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, pad_mode='pad',
                               padding=dilation, dilation=dilation, has_bias=False)
        self.bn2 = norm_layer(planes, momentum=0.1)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, has_bias=False)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU()
        self.downsample = downsample
        self.stride = stride

    def construct(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNetV1b(nn.Cell):

    def __init__(self, block, layers, num_classes=1000, dilated=True, deep_stem=True,
                 zero_init_residual=False, norm_layer=nn.BatchNorm2d):
        self.inplanes = 128 if deep_stem else 64
        super(ResNetV1b, self).__init__()
        if deep_stem:
            self.conv1 = nn.SequentialCell(
                nn.Conv2d(3, 64, 3, 2, pad_mode='pad', padding=1, has_bias=False),
                norm_layer(64),
                nn.ReLU(),
                nn.Conv2d(64, 64, 3, 1, pad_mode='pad', padding=1, has_bias=False),
                norm_layer(64),
                nn.ReLU(),
                nn.Conv2d(64, 128, 3, 1, pad_mode='pad', padding=1, has_bias=False)
            )
        else:
            self.conv1 = nn.Conv2d(3, 64, 7, 2, pad_mode='pad', padding=3, has_bias=False)
        self.bn1 = norm_layer(self.inplanes, momentum=0.1)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(3, 2, pad_mode='same')
        self.layer1 = self._make_layer(block, 64, layers[0], norm_layer=norm_layer)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, norm_layer=norm_layer)
        if dilated:
            self.layer3 = self._make_layer(block, 256, layers[2], stride=1, dilation=2, norm_layer=norm_layer)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=1, dilation=4, norm_layer=norm_layer)
        else:
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2, norm_layer=norm_layer)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=2, norm_layer=norm_layer)

        self.avgpool = ops.ReduceMean(keep_dims=True)
        self.fc = nn.Dense(512 * block.expansion, num_classes)

        for m in self.cells():
            if isinstance(m, nn.Conv2d):
                msconinit.HeUniform(m.weight, mode='fan_out', nonlinearity='relu')
            # elif isinstance(m, nn.BatchNorm2d):
            #     msconinit.Constant([1, m.weight])
            #     msconinit.Constant([0, m.bn1.bias])

        if zero_init_residual:
            for m in self.cells():
                if isinstance(m, BottleneckV1b):
                    constant = msconinit.Constant(0)
                    #msconinit.Constant([0, m.bn3.gamma])
                    constant(m.bn3.gamma)
                elif isinstance(m, BasicBlockV1b):
                    constant = msconinit.Constant(0)
                    #msconinit.Constant([0, m.bn2.gamma])
                    constant(m.bn2.gamma)

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1, norm_layer=nn.BatchNorm2d):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.SequentialCell(
                nn.Conv2d(self.inplanes, planes * block.expansion, 1, stride, has_bias=False),
                norm_layer(planes * block.expansion),
            )

        layers = []
        if dilation in (1, 2):
            layers.append(block(self.inplanes, planes, stride, dilation=1, downsample=downsample,
                                previous_dilation=dilation, norm_layer=norm_layer))
        elif dilation == 4:
            layers.append(block(self.inplanes, planes, stride, dilation=2, downsample=downsample,
                                previous_dilation=dilation, norm_layer=norm_layer))
        else:
            raise RuntimeError("=> unknown dilation size: {}".format(dilation))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation,
                                previous_dilation=dilation, norm_layer=norm_layer))

        return nn.SequentialCell(*layers)

    def construct(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x, (2, 3))
        x = x.view(x.shape[0], 2048)
        x = self.fc(x)

        return x

#
# def resnet18_v1b(pretrained=False, **kwargs):
#     model = ResNetV1b(BasicBlockV1b, [2, 2, 2, 2], **kwargs)
#     if pretrained:
#         old_dict = model_zoo.load_url(model_urls['resnet18'])
#         model_dict = model.state_dict()
#         old_dict = {k: v for k, v in old_dict.items() if (k in model_dict)}
#         model_dict.update(old_dict)
#         model.load_state_dict(model_dict)
#     return model
#
#
# def resnet34_v1b(pretrained=False, **kwargs):
#     model = ResNetV1b(BasicBlockV1b, [3, 4, 6, 3], **kwargs)
#     if pretrained:
#         old_dict = model_zoo.load_url(model_urls['resnet34'])
#         model_dict = model.state_dict()
#         old_dict = {k: v for k, v in old_dict.items() if (k in model_dict)}
#         model_dict.update(old_dict)
#         model.load_state_dict(model_dict)
#     return model
#
#
# def resnet50_v1b(pretrained=False, **kwargs):
#     model = ResNetV1b(BottleneckV1b, [3, 4, 6, 3], **kwargs)
#     if pretrained:
#         old_dict = model_zoo.load_url(model_urls['resnet50'])
#         model_dict = model.state_dict()
#         old_dict = {k: v for k, v in old_dict.items() if (k in model_dict)}
#         model_dict.update(old_dict)
#         model.load_state_dict(model_dict)
#     return model
#
#
# def resnet101_v1b(pretrained=False, **kwargs):
#     model = ResNetV1b(BottleneckV1b, [3, 4, 23, 3], **kwargs)
#     if pretrained:
#         old_dict = model_zoo.load_url(model_urls['resnet101'])
#         model_dict = model.state_dict()
#         old_dict = {k: v for k, v in old_dict.items() if (k in model_dict)}
#         model_dict.update(old_dict)
#         model.load_state_dict(model_dict)
#     return model
#
#
# def resnet152_v1b(pretrained=False, **kwargs):
#     model = ResNetV1b(BottleneckV1b, [3, 8, 36, 3], **kwargs)
#     if pretrained:
#         old_dict = model_zoo.load_url(model_urls['resnet152'])
#         model_dict = model.state_dict()
#         old_dict = {k: v for k, v in old_dict.items() if (k in model_dict)}
#         model_dict.update(old_dict)
#         model.load_state_dict(model_dict)
#     return model


# def resnet50_v1s(pretrained=True, root='/root/HRBEU-MedAI/bigpingping/ckpt/resnet-mindspore.ckpt', **kwargs):
#     model = ResNetV1b(BottleneckV1b, [3, 4, 6, 3], deep_stem=False, **kwargs)
#     if pretrained:
#         pretrained_ckpt = root
#         param_dict = load_checkpoint(pretrained_ckpt)
#         load_param_into_net(model, param_dict)
#         print("pretrained....")
#         # from ..model_store import get_resnet_file
#         # model.load_state_dict(ms.load_checkpoint(get_resnet_file('resnet50', root=root)), strict=False)
#     return model

def resnet50_v1s(pretrained=True, root='/root/HRBEU-MedAI/bigpingping/ckpt/torch-ms_resnet.ckpt', **kwargs):
    model = ResNetV1b(BottleneckV1b, [3, 4, 6, 3], deep_stem=False, **kwargs)
    if pretrained:
        pretrained_ckpt = root
        param_dict = load_checkpoint(pretrained_ckpt)
        load_param_into_net(model, param_dict)
        print("pretrained....")
        # from ..model_store import get_resnet_file
        # model.load_state_dict(ms.load_checkpoint(get_resnet_file('resnet50', root=root)), strict=False)
    return model

# def resnet101_v1s(pretrained=False, root='~/.torch/models', **kwargs):
#     model = ResNetV1b(BottleneckV1b, [3, 4, 23, 3], deep_stem=True, **kwargs)
#     if pretrained:
#         from ..model_store import get_resnet_file
#         model.load_state_dict(torch.load(get_resnet_file('resnet101', root=root)), strict=False)
#     return model
#
#
# def resnet152_v1s(pretrained=False, root='~/.torch/models', **kwargs):
#     model = ResNetV1b(BottleneckV1b, [3, 8, 36, 3], deep_stem=True, **kwargs)
#     if pretrained:
#         from ..model_store import get_resnet_file
#         model.load_state_dict(ms.load_checkpoint(get_resnet_file('resnet152', root=root)), strict=False)
#     return model


if __name__ == '__main__':
    #import torch

    # shape = (3, 3, 720, 720)
    # stdnormal = ms.ops.StandardNormal(seed=2)
    # img = stdnormal(shape)
    # print(img)
    # print(img.shape)
    # model = resnet50_v1s()
    # print('------------------------------------------------------------')#通过
    # output = model(img)
    # print(output)
    # print(output.shape)
    pass
