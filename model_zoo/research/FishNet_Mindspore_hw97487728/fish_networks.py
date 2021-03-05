import math
import mindspore as ms
import mindspore.nn as nn
from mindspore.ops import Concat, Reshape, ReduceSum, ResizeNearestNeighbor, ReduceMean, Squeeze

# ===================== Residual =====================
def _bn_relu_conv(in_c, out_c, **conv_kwargs):
    return nn.SequentialCell(
        nn.BatchNorm2d(in_c),
        nn.ReLU(),
        nn.Conv2d(in_c, out_c, **conv_kwargs),
    )


class ResBlock(nn.Cell):
    """
    Construct Basic Bottle-necked Residual Block module.

    Args:
        in_c : Number of channels in the input image
        out_c : Number of channels in the output image
        shortcut : Specific function for skip-connection
            Examples)
                'bn_relu_conv' for DownRefinementBlock
                'bn_relu_conv with channel reduction' for UpRefinementBlock
                'identity mapping' for regular connection
        stride : Stride of middle conv layer
        dilation : Dilation rate of middle conv layer

    Forwarding Path:
                ⎡        (shortcut)         ⎤
        input image - (BN-ReLU-Conv) * 3 - (add) -output
    """

    def __init__(self, in_c, out_c, shortcut=lambda x: x,
                 stride=1, dilation=1):
        super(ResBlock, self).__init__()

        mid_c = out_c // 4
        self.layers = nn.SequentialCell(
            _bn_relu_conv(in_c, mid_c, kernel_size=1, has_bias=False),
            _bn_relu_conv(mid_c, mid_c, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, has_bias=False, pad_mode='pad'),
            _bn_relu_conv(mid_c, out_c, kernel_size=1, has_bias=False),
        )

        self.shortcut = shortcut
        self.squeeze = Squeeze()

    def construct(self, x):
        return self.squeeze(self.layers(x)) + self.squeeze(self.shortcut(x))


class TransferBlock(nn.Cell):
    """
    Construct Transfer Block module.

    Args:
        ch : Number of channels in the input and output image
        num_blk : Number of Residual Blocks

    Forwarding Path:
        input image - (ResBlock) * num_blk - output
    """

    def __init__(self, ch, num_blk):
        super().__init__()

        layers = [ResBlock(ch, ch)]
        for _ in range(0, num_blk):
            layers.append(ResBlock(ch, ch))
        self.layers = nn.SequentialCell(layers)
        # self.layers = nn.SequentialCell(
        #     ResBlock(ch, ch)
        #     # *[ResBlock(ch, ch) for _ in range(0, num_blk)]  #
        # )

    def construct(self, x):
        return self.layers(x)


class DownStage(nn.Cell):
    """
    Construct a stage for each resolution.
    A DownStage is consisted of one DownRefinementBlock and several residual regular connection blocks.

    (Note: In fact, DownRefinementBlock is not used in FishHead according to original implementation.
           However, it seems needed to be used according to original paper.
           In this version, we followed original implementation, not original paper.)

    Args:
        in_c : Number of channels in the input image
        out_c : Number of channels in the output image
        num_blk : Number of Residual Blocks
        stride : Stride of shortcut conv layer

    Forwarding Path:
        input image - (ResBlock with Shortcut) - (ResBlock) * num_blk - (MaxPool) - output
    """

    def __init__(self, in_c, out_c, num_blk, stride=1):
        super().__init__()

        shortcut = _bn_relu_conv(in_c, out_c, kernel_size=1, stride=stride, has_bias=False)
        layers = [ResBlock(in_c, out_c, shortcut=shortcut)]
        for _ in range(1, num_blk):
            layers.append(ResBlock(out_c, out_c))
        layers.append(nn.MaxPool2d(2, stride=2))
        self.layer = nn.SequentialCell(layers)
        # self.layer = nn.SequentialCell(
        #     ResBlock(in_c, out_c, shortcut=shortcut),
        #     ResBlock(out_c, out_c),
        #     # *[ResBlock(out_c, out_c) for _ in range(1, num_blk)],  # for fish99, num_blk=[1, 1, 1]
        #     nn.MaxPool2d(2, stride=2)
        # )

    def construct(self, x):
        return self.layer(x)


class UpStage(nn.Cell):
    """
    Construct a stage for each resolution.
    A DownStage is consisted of one DownRefinementBlock and several residual regular connection blocks.
    Not like DownStage, this module reduces the number of channels of concatenated feature maps in the shortcut path.

    Args:
        in_c : Number of channels in the input image
        out_c : Number of channels in the output image
        num_blk : Number of Residual Blocks
        stride : Stride of shortcut conv layer

    Forwarding Path:
        input image - (ResBlock with Channel Reduction) - (ResBlock) * num_blk - (UpSample) - output
    """

    def __init__(self, in_c, out_c, num_blk, stride=1, dilation=1):
        super().__init__()
        self.k = in_c // out_c

        layers = [ResBlock(in_c, out_c, shortcut=self.channel_reduction, dilation=dilation)]
        for _ in range(1, num_blk):
            layers.append(ResBlock(out_c, out_c, dilation=dilation))
        self.layer = nn.SequentialCell(layers)
        # self.layer = nn.SequentialCell(
        #     ResBlock(in_c, out_c, shortcut=self.channel_reduction, dilation=dilation),
        #     ResBlock(out_c, out_c, dilation=dilation),
        #     # *[ResBlock(out_c, out_c, dilation=dilation) for _ in range(1, num_blk)],
        #     # nn.Upsample(scale_factor=2)
        # )

    def channel_reduction(self, x):
        n, c, h, w = x.shape
        reshape = Reshape()
        reduce_sum = ReduceSum(keep_dims=True)
        return reduce_sum(reshape(x, (n, c // self.k, self.k, h, w)), 2)
        # return x.view(n, c // self.k, self.k, *dim).sum(2)

    def construct(self, x):
        x = self.layer(x)
        n, c, h, w = x.shape
        up_sample = ResizeNearestNeighbor((h*2, w*2))
        x = up_sample(x)
        return x


# ===================== Fish Module =====================
class FishTail(nn.Cell):
    """
    Construct FishTail module.
    Each instances corresponds to each stages.

    Args:
        in_c : Number of channels in the input image
        out_c : Number of channels in the output image
        num_blk : Number of Residual Blocks

    Forwarding Path:
        input image - (DownStage) - output
    """
    def __init__(self, in_c, out_c, num_blk):
        super().__init__()
        self.layer = DownStage(in_c, out_c, num_blk)

    def construct(self, x):
        return self.layer(x)


class Bridge(nn.Cell):
    """
    Construct Bridge module.
    This module bridges the last FishTail stage and first FishBody stage.

    Args:
        ch : Number of channels in the input and output image
        num_blk : Number of Residual Blocks

    Forwarding Path:
                        r                        (SEBlock)                           ㄱ
        input image - (stem) - (ResBlock with Shortcut) - (ResBlock) * num_blk - (mul & sum) - output
    """

    def __init__(self, ch, num_blk):
        super().__init__()

        self.stem = nn.SequentialCell(
            nn.BatchNorm2d(ch),
            nn.ReLU(),
            nn.Conv2d(ch, ch // 2, kernel_size=1, has_bias=False),
            nn.BatchNorm2d(ch // 2),
            nn.ReLU(),
            nn.Conv2d(ch // 2, ch * 2, kernel_size=1, has_bias=True)
        )

        shortcut = _bn_relu_conv(ch * 2, ch, kernel_size=1, has_bias=False)
        self.layers = nn.SequentialCell(
            ResBlock(ch * 2, ch, shortcut=shortcut),
            *[ResBlock(ch, ch) for _ in range(1, num_blk)],
        )

        # https://github.com/kevin-ssy/FishNet/blob/master/models/fishnet.py#L45
        self.se_block_1 = nn.SequentialCell(nn.BatchNorm2d(ch * 2), nn.ReLU())
        self.AdaptiveAvgPool2d = ReduceMean(keep_dims=True)
        self.se_block_2 = nn.SequentialCell(nn.Conv2d(ch * 2, ch // 16, kernel_size=1),
                                            nn.ReLU(),
                                            nn.Conv2d(ch // 16, ch, kernel_size=1),
                                            nn.Sigmoid())

    def construct(self, x):
        x = self.stem(x)
        att_1 = self.se_block_1(x)
        att_1 = self.AdaptiveAvgPool2d(att_1, (2, 3))
        att = self.se_block_2(att_1)
        # att = self.se_block(x)
        out = self.layers(x)
        return (out * att) + att


class FishBody(nn.Cell):
    r"""Construct FishBody module.
    Each instances corresponds to each stages.


    Args:
        in_c : Number of channels in the input image
        out_c : Number of channels in the output image
        num_blk : Number of Residual Blocks
        trans_in_c : Number of channels in the transferred image
        num_trans : Number of Transfer Blocks
        dilation : Dilation rate of Conv in UpRefinementBlock

    Forwarding Path:
        input image - (UpStage)       ㄱ
        trans image - (transfer) --(concat)-- output
    """

    def __init__(self, in_c, out_c, num_blk,
                 trans_in_c, num_trans,
                 dilation=1):
        super().__init__()
        self.layer = UpStage(in_c, out_c, num_blk, dilation=dilation)
        self.transfer = TransferBlock(trans_in_c, num_trans)
        self.cat = Concat(axis=1)

    def construct(self, x, trans_x):
        x = self.layer(x)
        trans_x = self.transfer(trans_x)
        # print(x.shape, trans_x.shape)
        return self.cat((x, trans_x))


class FishHead(nn.Cell):
    r"""Construct FishHead module.
    Each instances corresponds to each stages.

    Different with Offical Code : we used shortcut layer in this Module. (shortcut layer is used according to the original paper)

    Args:
        in_c : Number of channels in the input image
        out_c : Number of channels in the output image
        num_blk : Number of Residual Blocks
        trans_in_c : Number of channels in the transferred image
        num_trans : Number of Transfer Blocks

    Forwarding Path:
        input image - (ResBlock) * num_blk - pool ㄱ
        trans image - (transfer)             --(concat)-- output
    """

    def __init__(self, in_c, out_c, num_blk,
                 trans_in_c, num_trans):
        super().__init__()

        self.layer = nn.SequentialCell(
            ResBlock(in_c, out_c),
            *[ResBlock(out_c, out_c) for _ in range(1, num_blk)],
            nn.MaxPool2d(2, stride=2)
        )
        self.transfer = TransferBlock(trans_in_c, num_trans)
        self.cat = Concat(axis=1)

    def construct(self, x, trans_x):
        x = self.layer(x)
        trans_x = self.transfer(trans_x)
        return self.cat((x, trans_x))


# ===================== FishNet =====================
def _conv_bn_relu(in_ch, out_ch, stride=1):
    return nn.SequentialCell(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=stride, has_bias=False, pad_mode='pad'),
                             nn.BatchNorm2d(out_ch),
                             nn.ReLU())


class Fishnet(nn.Cell):
    """
    Construct entire networks

    Args:
        start_c : Number of channels of input image
                  Note that it is NOT the number of channels in initial input image,
                            and it IS the number of output channel of stem
        num_cls : Number of classes
        stride : Stride of middle conv layer
        tail_num_blk : list of the numbers of Conv blocks in each FishTail stages
        body_num_blk : list of the numbers of Conv blocks in each FishBody stages
        head_num_blk : list of the numbers of Conv blocks in each FishHead stages
            (Note : `*_num_blk` includes 1 Residual blocks in the start of each stages)
        body_num_trans : list of the numbers of Conv blocks in transfer paths in each FishTail stages
        head_num_trans : list of the numbers of Conv blocks in transfer paths in each FishHead stages
        tail_channels : list of the number of in, out channel of each stages
        body_channels : list of the number of in, out channel of each stages
        head_channels : list of the number of in, out channel of each stages

    """

    def __init__(self, start_c=64, num_cls=1000,
                 tail_num_blk=[], bridge_num_blk=2,
                 body_num_blk=[], body_num_trans=[],
                 head_num_blk=[], head_num_trans=[],
                 tail_channels=[], body_channels=[], head_channels=[]):
        super().__init__()
        self.stem = nn.SequentialCell(
            _conv_bn_relu(3, start_c // 2, stride=2),
            _conv_bn_relu(start_c // 2, start_c // 2),
            _conv_bn_relu(start_c // 2, start_c),
            nn.MaxPool2d(3, stride=2, pad_mode='same')
        )

        print("FishNet Initialzation Start")

        self.tail_layer = nn.CellList()
        for i, num_blk in enumerate(tail_num_blk):
            layer = FishTail(tail_channels[i], tail_channels[i + 1], num_blk)
            self.tail_layer.append(layer)

        self.bridge = Bridge(tail_channels[-1], bridge_num_blk)

        # First body module is not change feature map channel
        self.body_layer = nn.CellList()
        for i, (num_blk, num_trans) in enumerate(zip(body_num_blk, body_num_trans)):
            layer = FishBody(body_channels[i][0], body_channels[i][1], num_blk,
                             tail_channels[-i - 2], num_trans, dilation=2 ** i)
            self.body_layer.append(layer)

        self.head_layer = nn.CellList()
        for i, (num_blk, num_trans) in enumerate(zip(head_num_blk, head_num_trans)):
            layer = FishHead(head_channels[i][0], head_channels[i][1], num_blk,
                             body_channels[-i - 1][0], num_trans)
            self.head_layer.append(layer)

        last_c = head_channels[-1][1]
        self.AdaptiveAvgPool2d = ReduceMean(keep_dims=True)  # (2, 3)
        self.classifier_1 = nn.SequentialCell(nn.BatchNorm2d(last_c),
                                              nn.ReLU(),
                                              nn.Conv2d(last_c, last_c // 2, 1, has_bias=False),
                                              nn.BatchNorm2d(last_c // 2),
                                              nn.ReLU())
        self.classifier = nn.SequentialCell([nn.Conv2d(last_c // 2, num_cls, 1, has_bias=True)])
        self.squeeze = Squeeze()
        # self.classifier = nn.SequentialCell(
        #     nn.BatchNorm2d(last_c),
        #     nn.ReLU(),
        #     nn.Conv2d(last_c, last_c // 2, 1, bias=False),
        #     nn.BatchNorm2d(last_c // 2),
        #     nn.ReLU(),
        #     nn.AdaptiveAvgPool2d(1),
        #     nn.Conv2d(last_c // 2, num_cls, 1, bias=True)
        # )

        self._init_weights()

    def _init_weights(self):
        for m in self.cells():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def construct(self, x):
        stem = self.stem(x)
        tail_features = [stem]
        for t in self.tail_layer:
            last_feature = tail_features[-1]
            tail_features += [t(last_feature)]

        bridge = self.bridge(tail_features[-1])

        body_features = [bridge]
        for b, tail in zip(self.body_layer, reversed(tail_features[:-1])):
            last_feature = body_features[-1]
            body_features += [b(last_feature, tail)]

        head_features = [body_features[-1]]
        for h, body in zip(self.head_layer, reversed(body_features[:-1])):
            last_feature = head_features[-1]
            head_features += [h(last_feature, body)]

        out_1 = self.classifier_1(head_features[-1])
        out_1 = self.AdaptiveAvgPool2d(out_1, (2, 3))
        out = self.classifier(out_1)
        # out = self.classifier(head_features[-1])
        return self.squeeze(out)


# ===================== Net Factory =====================
def _calc_channel(start_c, num_blk):
    """
    Calculate the number of in and out channels of each stages in FishNet.

    Example:
        fish150 : start channel=64, num_blk=3,
        tail channels : Grow double in each stages,
                        [64, 128, 256 ...] = [start channel ** (2**num_blk) ....]
        body channels : In first stage, in_channel and out_channel is the same,
                        but the other layers, the number of output channels is half of the number of input channel
                        Add the number of transfer channels to the number of output channels
                        The numbers of transfer channels are reverse of the tail channel[:-2]
                        [(512, 512), + 256
                         (768, 384), + 128
                         (512, 256)] + 64
        head channels : The number of input channels and output channels is the same.
                        Add the number of transfer channels to the number of output channels
                        The numbers of transfer channels are reverse of the tail channel[:-2]
                        [(320, 320),   + 512
                         (832, 832),   + 768
                         (1600, 1600)] + 512

    """

    tail_channels = [start_c]
    for i in range(num_blk):
        tail_channels.append(tail_channels[-1] * 2)
    print("Tail Channels : ", tail_channels)

    in_c, transfer_c = tail_channels[-1], tail_channels[-2]
    body_channels = [(in_c, in_c), (in_c + transfer_c, (in_c + transfer_c)//2)]
    # First body module is not change feature map channel
    for i in range(1, num_blk-1):
        transfer_c = tail_channels[-i-2]
        in_c = body_channels[-1][1] + transfer_c
        body_channels.append((in_c, in_c//2))
    print("Body Channels : ", body_channels)

    in_c = body_channels[-1][1] + tail_channels[0]
    head_channels = [(in_c, in_c)]
    for i in range(num_blk):
        transfer_c = body_channels[-i-1][0]
        in_c = head_channels[-1][1] + transfer_c
        head_channels.append((in_c, in_c))
    print("Head Channels : ", head_channels)
    return {"tail_channels":tail_channels, "body_channels":body_channels, "head_channels":head_channels}


def fish99(num_cls=1000):
    start_c = 64

    tail_num_blk = [2, 2, 6]
    bridge_num_blk = 2

    body_num_blk = [1, 1, 1]
    body_num_trans = [1, 1, 1]

    head_num_blk = [1, 2, 2]
    head_num_trans = [1, 1, 4]

    net_channel = _calc_channel(start_c, len(tail_num_blk))

    return Fishnet(start_c, num_cls,
                   tail_num_blk, bridge_num_blk,
                   body_num_blk, body_num_trans,
                   head_num_blk, head_num_trans,
                   **net_channel)

