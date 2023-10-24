import importlib
from typing import Optional
from mindspore import nn, Tensor


class BasicBlock(nn.Cell):

    expansion: int = 1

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
        super(BasicBlock, self).__init__()
        if group != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        importlib.import_module(ops.__name__)
        self.cbn1 = ops.ConvBn2d(
            inplanes,
            planes,
            kernel_size=3,
            stride=stride,
            pad_mode='pad',
            padding=dilation,
            group=group,
            has_bias=False,
            dilation=dilation
        )
        self.relu = ops.ReLU()
        self.cbn2 = ops.ConvBn2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            pad_mode='pad',
            padding=dilation,
            group=group,
            has_bias=False,
            dilation=dilation,
        )
        self.downsample = downsample
        self.stride = stride

    def construct(self, x: Tensor) -> Tensor:
        identity = x

        out = self.cbn1(x)
        out = self.relu(out)

        out = self.cbn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out
