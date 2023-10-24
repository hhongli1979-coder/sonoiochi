from typing import Optional
import importlib
from mindspore import nn, Tensor


class Bottleneck(nn.Cell):

    expansion: int = 4

    def __init__(
            self,
            ops: 'module',
            inplanes: int,
            planes: int,
            stride: int = 1,
            downsample: Optional[nn.Cell] = None,
            group: int = 1,
            base_width: int = 64,
            dilation: int = 1
    ) -> None:
        super(Bottleneck, self).__init__()
        width = int(planes * (base_width / 64.0)) * group
        importlib.import_module(ops.__name__)
        self.cbn1 = ops.ConvBn2d(
            inplanes,
            width,
            kernel_size=1,
            stride=1,
            has_bias=False
        )
        self.cbn2 = ops.ConvBn2d(
            width,
            width,
            kernel_size=3,
            stride=stride,
            pad_mode='pad',
            padding=dilation,
            group=group,
            has_bias=False,
            dilation=dilation,
        )
        self.cbn3 = ops.ConvBn2d(
            width,
            planes * self.expansion,
            kernel_size=1,
            stride=1,
            has_bias=False
        )
        self.relu = ops.ReLU()
        self.downsample = downsample
        self.stride = stride

    def construct(self, x: Tensor) -> Tensor:
        identity = x

        out = self.cbn1(x)
        out = self.relu(out)

        out = self.cbn2(out)
        out = self.relu(out)

        out = self.cbn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out
