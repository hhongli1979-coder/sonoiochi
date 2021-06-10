import mindspore.nn as nn
import mindspore.ops.operations as F
from mindspore.ops import Maximum
from mindspore.ops import DepthToSpace as dts
from mindspore.common.initializer import TruncatedNormal
from mindspore.nn import CentralCrop
from mindspore.common.initializer import XavierUniform
import numpy as np
import mindspore as ms
# np.random.seed(0)
# i = np.random.normal(0.01)
ms.set_seed(1212)


class lrelu(nn.Cell):

    def __init__(self):
        super(lrelu, self).__init__()
        self.max = Maximum()

    def construct(self, x):
        return self.max(x * 0.2, x)


class DoubleConv(nn.Cell):

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(DoubleConv, self).__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.kernel_init = XavierUniform()
        self.double_conv = nn.SequentialCell(
            [nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, pad_mode="same", weight_init=self.kernel_init),
             lrelu(),
             nn.Conv2d(mid_channels, out_channels, kernel_size=3, stride=1, pad_mode="same", weight_init=self.kernel_init),
             lrelu()]
            )

    def construct(self, x):
        return self.double_conv(x)


class Down(nn.Cell):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()

        self.maxpool_conv = nn.SequentialCell(
            [nn.MaxPool2d(kernel_size=2, stride=2, pad_mode="same"),
             DoubleConv(in_channels, out_channels)]
        )

    def construct(self, x):
        return self.maxpool_conv(x)


class Up(nn.Cell):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        self.concat = F.Concat(axis=1)
        self.kernel_init = TruncatedNormal(0.02)
        # self.kernel_init = 0.01
        self.conv = DoubleConv(in_channels, out_channels)
        self.up = nn.Conv2dTranspose(in_channels, in_channels // 2, kernel_size=2, stride=2,
                                     pad_mode='same', weight_init=self.kernel_init)

    def construct(self, x1, x2):
        x1 = self.up(x1)
        # x1 = self.relu(x1)
        # x2 = self.center_crop(x2)
        x = self.concat((x1, x2))
        return self.conv(x)


class OutConv(nn.Cell):
    '''
        最后一次卷积
    '''
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.kernel_init = XavierUniform()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1,pad_mode='same', weight_init=self.kernel_init)
        self.DtS = dts(block_size=2)

    def construct(self, x):
        x = self.conv(x)
        x = self.DtS(x)
        return x




