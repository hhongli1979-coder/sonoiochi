"""
使用基于AST的方案进行脚本迁移，将Pytorch模型文件转换为MindSpore模型文件，再用MindSpore官网中的 算子匹配 ==> API映射 来
修改不支持的算子。
# ///表示修改
# ////表示新增
"""
import mindspore
import mindspore.nn as nn
import mindspore.ops.operations as P
from mindspore.ops import functional as F


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_channels=in_planes, out_channels=out_planes, kernel_size=3, stride=stride, pad_mode='pad',
                     padding=1, has_bias=False)


class BasicBlock(nn.Cell):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, use_cbam=False):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(num_features=planes, momentum=0.9)
        self.relu = nn.ReLU()
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(num_features=planes, momentum=0.9)
        self.downsample = downsample
        self.stride = stride

        if use_cbam:
            self.cbam = CBAM(planes, 16)
        else:
            self.cbam = None

    def construct(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        if not self.cbam is None:
            out = self.cbam(out)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Cell):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, use_cbam=False):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=inplanes, out_channels=planes, kernel_size=1, pad_mode='pad', has_bias=False)
        self.bn1 = nn.BatchNorm2d(num_features=planes, momentum=0.9)
        self.conv2 = nn.Conv2d(in_channels=planes, out_channels=planes, kernel_size=3, stride=stride, pad_mode='pad', padding=1, has_bias=False)
        self.bn2 = nn.BatchNorm2d(num_features=planes, momentum=0.9)
        self.conv3 = nn.Conv2d(in_channels=planes, out_channels=planes * 4, kernel_size=1, pad_mode='pad', has_bias=False)
        self.bn3 = nn.BatchNorm2d(num_features=planes * 4, momentum=0.9)
        self.relu = nn.ReLU()
        self.downsample = downsample
        self.stride = stride

        if use_cbam:
            self.cbam = CBAM(planes * 4, 16)
        else:
            self.cbam = None

    def construct(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        if not self.cbam is None:
            out = self.cbam(out)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Cell):
    def __init__(self, block, layers, network_type, num_classes, att_type=None):
        self.inplanes = 64
        super(ResNet, self).__init__()
        self.network_type = network_type
        # different model config between ImageNet and CIFAR 
        if network_type == "ImageNet":
            self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, pad_mode='pad', padding=3, has_bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='same')
            self.avgpool = nn.AvgPool2d(kernel_size=7, stride=7, pad_mode='valid')
        else:
            self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, pad_mode='pad', padding=1, has_bias=False)

        self.bn1 = nn.BatchNorm2d(num_features=64, momentum=0.9)
        self.relu = nn.ReLU()

        if att_type == 'BAM':
            self.bam1 = BAM(64 * block.expansion)
            self.bam2 = BAM(128 * block.expansion)
            self.bam3 = BAM(256 * block.expansion)
        else:
            self.bam1, self.bam2, self.bam3 = None, None, None

        self.layer1 = self._make_layer(block, 64, layers[0], att_type=att_type)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, att_type=att_type)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, att_type=att_type)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, att_type=att_type)

        self.fc = nn.Dense(in_channels=512 * block.expansion, out_channels=num_classes)

        # ///
        # init.kaiming_normal(self.fc.weight)
        # for key in self.state_dict():
        #     if key.split('.')[-1] == "weight":
        #         if "conv" in key:
        #             init.kaiming_normal(self.state_dict()[key], mode='fan_out')
        #         if "bn" in key:
        #             if "SpatialGate" in key:
        #                 self.state_dict()[key][...] = 0
        #             else:
        #                 self.state_dict()[key][...] = 1
        #     elif key.split(".")[-1] == 'bias':
        #         self.state_dict()[key][...] = 0

    def _make_layer(self, block, planes, blocks, stride=1, att_type=None):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.SequentialCell([
                nn.Conv2d(in_channels=self.inplanes, out_channels=planes * block.expansion, kernel_size=1, stride=stride, pad_mode='pad', has_bias=False),
                nn.BatchNorm2d(num_features=planes * block.expansion, momentum=0.9),
            ])

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, use_cbam=att_type == 'CBAM'))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, use_cbam=att_type == 'CBAM'))

        return nn.SequentialCell(layers)  # ///

    def construct(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        if self.network_type == "ImageNet":
            x = self.maxpool(x)

        x = self.layer1(x)
        if not self.bam1 is None:
            x = self.bam1(x)

        x = self.layer2(x)
        if not self.bam2 is None:
            x = self.bam2(x)

        x = self.layer3(x)
        if not self.bam3 is None:
            x = self.bam3(x)

        x = self.layer4(x)

        if self.network_type == "ImageNet":
            x = self.avgpool(x)
        else:
            x = P.AvgPool(4, 4, 'valid')(x)
        x = P.Reshape()(x, (P.Shape()(x)[0], -1,))
        x = self.fc(x)
        return x


def ResidualNet(network_type, depth, num_classes, att_type):
    assert network_type in ["ImageNet", "CIFAR10", "CIFAR100"], "network type should be ImageNet or CIFAR10 / CIFAR100"
    assert depth in [18, 34, 50, 101], 'network depth should be 18, 34, 50 or 101'

    if depth == 18:
        model = ResNet(BasicBlock, [2, 2, 2, 2], network_type, num_classes, att_type)

    elif depth == 34:
        model = ResNet(BasicBlock, [3, 4, 6, 3], network_type, num_classes, att_type)

    elif depth == 50:
        model = ResNet(Bottleneck, [3, 4, 6, 3], network_type, num_classes, att_type)

    elif depth == 101:
        model = ResNet(Bottleneck, [3, 4, 23, 3], network_type, num_classes, att_type)

    return model


# BAM================================================================================================================
class Flatten(nn.Cell):
    def construct(self, x):
        return P.Reshape()(x, (P.Shape()(x)[0], -1,))


class ChannelGate(nn.Cell):
    def __init__(self, gate_channel, reduction_ratio=16, num_layers=1):
        super(ChannelGate, self).__init__()
        # self.gate_activation = gate_activation
        self.gate_c_list = [Flatten()]  # ///
        # self.gate_c.add_module('flatten', Flatten())  # ///
        gate_channels = [gate_channel]
        gate_channels += [gate_channel // reduction_ratio] * num_layers
        gate_channels += [gate_channel]
        for i in range(len(gate_channels) - 2):
            self.gate_c_list.append(nn.Dense(in_channels=gate_channels[i], out_channels=gate_channels[i + 1]))  # ///
            self.gate_c_list.append(nn.BatchNorm1d(num_features=gate_channels[i + 1], momentum=0.9))  # ///
            self.gate_c_list.append(nn.ReLU())  # ///
        self.gate_c_list.append(nn.Dense(in_channels=gate_channels[-2], out_channels=gate_channels[-1]))  # ///
        self.gate_c = nn.SequentialCell(self.gate_c_list)  # ///

    def construct(self, in_tensor):
        # avg_pool = P.AvgPool(in_tensor.size(2), 'valid', in_tensor.size(2))(in_tensor)
        size = F.shape(in_tensor)  # ////
        # avg_pool = P.AvgPool(padding="VALID", ksize=size[2], strides=size[2])(in_tensor)  # ///
        avg_pool = P.AvgPool(size[2], size[2])(in_tensor)  # ///
        expand_dims = P.ExpandDims()  # ////
        need = self.gate_c(avg_pool)  # ////
        need = expand_dims(need, 2)  # ////
        need = expand_dims(need, 3)  # ////
        broadcast_to = P.BroadcastTo(size)  # ////
        need = broadcast_to(need)  # ////
        return need  # ///


class SpatialGate(nn.Cell):
    def __init__(self, gate_channel, reduction_ratio=16, dilation_conv_num=2, dilation_val=4):
        super(SpatialGate, self).__init__()
        self.gate_s_list = [nn.Conv2d(in_channels=gate_channel, out_channels=gate_channel // reduction_ratio,
                                      kernel_size=1, pad_mode='pad', has_bias=True)]  # ///
        self.gate_s_list.append(nn.BatchNorm2d(num_features=gate_channel // reduction_ratio, momentum=0.9))  # ///
        self.gate_s_list.append(nn.ReLU())  # ///
        for i in range(dilation_conv_num):
            self.gate_s_list.append(nn.Conv2d(in_channels=gate_channel // reduction_ratio,
                                              out_channels=gate_channel // reduction_ratio, kernel_size=3,
                                              pad_mode='pad', padding=dilation_val, dilation=dilation_val,
                                              has_bias=True))
            self.gate_s_list.append(nn.BatchNorm2d(num_features=gate_channel // reduction_ratio, momentum=0.9))
            self.gate_s_list.append(nn.ReLU())
        self.gate_s_list.append(nn.Conv2d(in_channels=gate_channel // reduction_ratio, out_channels=1, kernel_size=1,
                                          pad_mode='pad', has_bias=True))
        self.gate_s = nn.SequentialCell(self.gate_s_list)

    def construct(self, in_tensor):
        size = F.shape(in_tensor)  # ////
        broadcast_to = P.BroadcastTo(size)  # ////
        return broadcast_to(self.gate_s(in_tensor))  # ///


class BAM(nn.Cell):
    def __init__(self, gate_channel):
        super(BAM, self).__init__()
        self.channel_att = ChannelGate(gate_channel)
        self.spatial_att = SpatialGate(gate_channel)

    def construct(self, in_tensor):
        att = 1 + P.Sigmoid()(self.channel_att(in_tensor) * self.spatial_att(in_tensor))
        return att * in_tensor
