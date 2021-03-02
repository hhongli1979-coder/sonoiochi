import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.ops import AvgPool, MaxPool, Sigmoid, ReduceMax, ReduceMean, ExpandDims, Tile
from mindspore.common.initializer import Normal, HeUniform


# ==================== Attention Modules ====================
class BasicConv(nn.Cell):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, group=groups, has_bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class Flatten(nn.Cell):
    def construct(self, x):
        return x.view(x.shape[0], -1)


class ChannelGate(nn.Cell):
    def __init__(self, gate_channels):
        super(ChannelGate, self).__init__()
        reduction_ratio = 16
        self.mlp = nn.SequentialCell(
            nn.Flatten(),
            nn.Dense(gate_channels, gate_channels // reduction_ratio),
            nn.ReLU(),
            nn.Dense(gate_channels // reduction_ratio, gate_channels)
        )

    def construct(self, x):
        # avg pool
        avg_pool = AvgPool(ksize=(x.shape[2], x.shape[3]), strides=(x.shape[2], x.shape[3]))(x)
        channel_att_raw = self.mlp(avg_pool)
        # max pool
        max_pool = MaxPool(ksize=(x.shape[2], x.shape[3]), strides=(x.shape[2], x.shape[3]))(x)
        channel_att_raw = channel_att_raw + self.mlp(max_pool)
        scale = Sigmoid()(channel_att_raw)
        # print(scale.shape, x.shape)  # (16, 256) (16, 256, 56, 56)
        scale = ExpandDims()(scale, -1)
        scale = ExpandDims()(scale, -1)
        scale = Tile()(scale, (1, 1, x.shape[2], x.shape[3]))
        # print(scale.shape, x.shape)
        # scale = scale.expand_as(x)  # N C H W
        return x * scale


# class ChannelGate(nn.Cell):
#     def __int__(self, gate_channels):
#         super(ChannelGate, self).__int__()
#         reduction_ratio = 16
#         self.mlp = nn.SequentialCell(
#             Flatten(),
#             nn.Dense(gate_channels, gate_channels // reduction_ratio),
#             nn.ReLU(),
#             nn.Dense(gate_channels // reduction_ratio, gate_channels)
#         )
#         self.pool_types = ['avg', 'max']
#
#     def construct(self, x):
#         channel_att_sum = None
#         for pool_type in ['avg', 'max']:
#             if pool_type == 'avg':
#                 avg_pool = AvgPool(ksize=(x.shape[2], x.shape[3]), strides=(x.shape[2], x.shape[3]))(x)
#                 channel_att_raw = self.mlp(avg_pool)
#             elif pool_type == 'max':
#                 max_pool = MaxPool(ksize=(x.shape[2], x.shape[3]), strides=(x.shape[2], x.shape[3]))(x)
#                 channel_att_raw = self.mlp(max_pool)
#             # elif pool_type == 'lp':
#             #     lp_pool = F.lp_pool2d(x, 2, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
#             #     channel_att_raw = self.mlp(lp_pool)
#             # elif pool_type == 'lse':
#             #     # LSE pool only
#             #     lse_pool = logsumexp_2d(x)
#             #     channel_att_raw = self.mlp(lse_pool)
#
#             if channel_att_sum is None:
#                 channel_att_sum = channel_att_raw
#             else:
#                 channel_att_sum = channel_att_sum + channel_att_raw
#
#         scale = Sigmoid()(channel_att_sum).unsqueeze(2).unsqueeze(3).expand_as(x)  # N C H W
#         return x * scale


class ChannelPool(nn.Cell):
    def construct(self, x):
        a = ReduceMax(keep_dims=True)(x)
        b = ReduceMean(keep_dims=True)(x)
        return P.Concat(axis=1)(a, b)  # 这个算子需要改写


class SpatialGate(nn.Cell):
    def __int__(self):
        super(SpatialGate, self).__int__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False)

    def construct(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = Sigmoid()(x_out)  # broadcasting
        return x * scale


class CBAM(nn.Cell):
    def __init__(self, gate_channels, no_spatial=True):
        super(CBAM, self).__init__()
        self.ChannelGate = ChannelGate(gate_channels)
        self.no_spatial = no_spatial
        if not no_spatial:
            self.SpatialGate = SpatialGate()

    def construct(self, x):
        x_out = self.ChannelGate(x)
        if not self.no_spatial:
            x_out = self.SpatialGate(x_out)
        return x_out


class BAM(nn.Cell):
    def __int__(self, gate_channel):
        super(BAM, self).__int__()
        self.channel_att = ChannelGate(gate_channel)
        self.spatial_att = SpatialGate(gate_channel)

    def construct(self, in_tensor):
        att = 1 + Sigmoid()(self.channel_att(in_tensor) * self.spatial_att(in_tensor))
        return att * in_tensor


# ==================== ResNet Modules ====================
def _weight_variable():
    init_value = HeUniform()
    return init_value


def _conv3x3(in_channel, out_channel, stride=1):
    weight = _weight_variable()
    return nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride,
                     padding=1, pad_mode='pad', weight_init=weight)


def _conv1x1(in_channel, out_channel, stride=1):
    weight = _weight_variable()
    return nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=stride,
                     padding=0, pad_mode='pad', weight_init=weight)


def _conv7x7(in_channel, out_channel, stride=1):
    weight = _weight_variable()
    return nn.Conv2d(in_channel, out_channel, kernel_size=7, stride=stride,
                     padding=3, pad_mode='pad', weight_init=weight)


def _bn(channel):
    return nn.BatchNorm2d(channel, eps=1e-4, momentum=0.9, gamma_init=1, beta_init=0,
                          moving_mean_init=0, moving_var_init=1)


def _bn_last(channel):
    return nn.BatchNorm2d(channel, eps=1e-4, momentum=0.9, gamma_init=0, beta_init=0,
                          moving_mean_init=0, moving_var_init=1)


def _fc(in_channel, out_channel):
    weight = _weight_variable()
    return nn.Dense(in_channel, out_channel, has_bias=True, weight_init=weight, bias_init=0)


class BasicBlock:
    pass


class Bottleneck(nn.Cell):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, use_cbam=False):
        super(Bottleneck, self).__init__()
        self.conv1 = _conv1x1(inplanes, planes)
        self.bn1 = _bn(planes)
        self.conv2 = _conv3x3(planes, planes, stride=stride)
        self.bn2 = _bn(planes)
        self.conv3 = _conv1x1(planes, planes*4, stride=1)
        self.bn3 = _bn_last(planes*4)
        self.relu = nn.ReLU()
        self.downsample = downsample
        self.stride = stride

        if use_cbam:
            self.cbam = CBAM(planes * 4)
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
        super(ResNet, self).__init__()
        self.inplanes = 64
        self.network_type = network_type
        # different model config between ImageNet and CIFAR
        if network_type == "ImageNet":
            self.conv1 = _conv7x7(3, 64, stride=2)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode="same")
            self.avgpool = P.AvgPool(7, 1)
        else:
            self.conv1 = _conv7x7(3, 64, stride=2)

        self.bn1 = _bn(64)
        self.relu = P.ReLU()

        if att_type == 'BAM':
            self.bam1 = BAM(64*block.expansion)
            self.bam2 = BAM(128*block.expansion)
            self.bam3 = BAM(256*block.expansion)
        else:
            self.bam1, self.bam2, self.bam3 = None, None, None

        self.layer1 = self._make_layer(block, 64,  layers[0], att_type=att_type)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, att_type=att_type)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, att_type=att_type)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, att_type=att_type)

        self.fc = _fc(512 * block.expansion, num_classes)

        # init.kaiming_normal(self.fc.weight)
        # for key in self.state_dict():
        #     if key.split('.')[-1]=="weight":
        #         if "conv" in key:
        #             init.kaiming_normal(self.state_dict()[key], mode='fan_out')
        #         if "bn" in key:
        #             if "SpatialGate" in key:
        #                 self.state_dict()[key][...] = 0
        #             else:
        #                 self.state_dict()[key][...] = 1
        #     elif key.split(".")[-1]=='bias':
        #         self.state_dict()[key][...] = 0

    def _make_layer(self, block, planes, blocks, stride=1, att_type=None):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.SequentialCell(
                _conv1x1(self.inplanes, planes * block.expansion, stride=stride),
                _bn(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, use_cbam=att_type=='CBAM'))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, use_cbam=att_type=='CBAM'))

        return nn.SequentialCell(*layers)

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
            x = self.avgpool(x)
        x = nn.Flatten()(x)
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



# class ResidualBlock(nn.Cell):
#     def __init__(self, in_channel, out_channel, stride=1, use_cbam=False):
#         super(ResidualBlock, self).__init__()
#         self.expansion = 4
#         channel = out_channel // self.expansion
#         self.conv1 = _conv1x1(in_channel, channel, stride=1)
#         self.bn1 = _bn(channel)
#         self.conv2 = _conv3x3(channel, channel, stride=stride)
#         self.bn2 = _bn(channel)
#
#         self.conv3 = _conv1x1(channel, out_channel, stride=1)
#         self.bn3 = _bn_last(out_channel)
#         self.relu = nn.ReLU()
#
#         self.down_sample = False
#
#         if stride != 1 or in_channel != out_channel:
#             self.down_sample = True
#         self.down_sample_layer = None
#
#         if self.down_sample:
#             self.down_sample_layer = nn.SequentialCell([_conv1x1(in_channel, out_channel, stride), _bn(out_channel)])
#         self.add = P.TensorAdd()
#
#         if use_cbam:
#             self.cbam = CBAM(out_channel * 4)
#         else:
#             self.cbam = None
#
#     def construct(self, x):
#         identity = x
#         out = self.conv1(x)
#         out = self.bn1(out)
#         out = self.relu(out)
#         out = self.conv2(out)
#         out = self.bn2(out)
#         out = self.relu(out)
#         out = self.conv3(out)
#         out = self.bn3(out)
#
#         if self.down_sample:
#             identity = self.down_sample_layer(identity)
#
#         if not self.cbam is None:
#             out = self.cbam(out)
#
#         out = self.add(out, identity)
#         out = self.relu(out)
#
#         return out
#
#
# class ResNet(nn.Cell):
#     def __init__(self, block, layer_nums, in_channels, out_channels, strides, num_classes, att_type=None):
#         super(ResNet, self).__init__()
#         if not len(layer_nums) == len(in_channels) == len(out_channels) == 4:
#             raise ValueError("the length of layer_num, in_channels, out_channels list must be 4!")
#         self.conv1 = _conv7x7(3, 64, stride=2)
#         self.bn1 = _bn(64)
#         self.relu = P.ReLU()
#         self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode="same")
#
#         if att_type == 'BAM':
#             self.bam1 = BAM(64 * block.expansion)
#             self.bam2 = BAM(128 * block.expansion)
#             self.bam3 = BAM(256 * block.expansion)
#         else:
#             self.bam1, self.bam2, self.bam3 = None, None, None
#
#         self.layer1 = self._make_layer(block,
#                                        layer_nums[0],
#                                        in_channel=in_channels[0],
#                                        out_channel=out_channels[0],
#                                        stride=strides[0], att_type=att_type)
#         self.layer2 = self._make_layer(block,
#                                        layer_nums[1],
#                                        in_channel=in_channels[1],
#                                        out_channel=out_channels[1],
#                                        stride=strides[1], att_type=att_type)
#         self.layer3 = self._make_layer(block,
#                                        layer_nums[2],
#                                        in_channel=in_channels[2],
#                                        out_channel=out_channels[2],
#                                        stride=strides[2], att_type=att_type)
#         self.layer4 = self._make_layer(block,
#                                        layer_nums[3],
#                                        in_channel=in_channels[3],
#                                        out_channel=out_channels[3],
#                                        stride=strides[3], att_type=att_type)
#
#         self.avg_pool = P.AvgPool(7, 1)
#         self.flatten = nn.Flatten()
#         self.end_point = _fc(out_channels[3], num_classes)
#
#     def _make_layer(self, block, layer_num, in_channel, out_channel, stride, att_type=None):
#         layers = []
#
#         resnet_block = block(in_channel, out_channel, stride=stride, use_cbam=att_type == 'CBAM')
#         layers.append(resnet_block)
#         for _ in range(1, layer_num):
#             resnet_block = block(out_channel, out_channel, stride=1, use_cbam=att_type == 'CBAM')
#             layers.append(resnet_block)
#         return nn.SequentialCell(layers)
#
#     def construct(self, x):
#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
#         c1 = self.maxpool(x)
#
#         c2 = self.layer1(c1)
#         if not self.bam1 is None:
#             c2 = self.bam1(c2)
#
#         c3 = self.layer2(c2)
#         if not self.bam2 is None:
#             c3 = self.bam2(c3)
#
#         c4 = self.layer3(c3)
#         if not self.bam3 is None:
#             c4 = self.bam3(c4)
#
#         c5 = self.layer4(c4)
#
#         out = self.avg_pool(c5)
#         out = self.flatten(out)
#         out = self.end_point(out)
#
#         return out
#
#
# def resnet50(class_num=1001, dtype="fp16", att_type=None):
#     global format_
#     if dtype == "fp32":
#         format_ = "NCHW"
#     return ResNet(ResidualBlock,
#                   [3, 4, 6, 3],
#                   [64, 256, 512, 1024],
#                   [256, 512, 1024, 2048],
#                   [1, 2, 2, 2],
#                   class_num, att_type)



