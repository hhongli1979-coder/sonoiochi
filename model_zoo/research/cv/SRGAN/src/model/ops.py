import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np
import mindspore.common.dtype as mstype
from mindspore import context


class _conv(nn.Cell):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, has_bias,pad_mode):
        super(_conv, self).__init__()
        shape=(out_channels,in_channels,kernel_size,kernel_size)
        mean = Tensor(np.zeros((out_channels,in_channels,kernel_size,kernel_size)),mstype.float32)
        stddev = Tensor(0.02, mstype.float32)
        weight=ops.normal(shape,mean,stddev)
     
        zeros=ops.Zeros
        bias=Tensor(np.zeros((out_channels)),mstype.float32)
        self._conv=nn.Conv2d(in_channels,out_channels, kernel_size = kernel_size, stride = stride, padding = (kernel_size) // 2,pad_mode="pad",has_bias=True,weight_init=weight,bias_init=bias)
    def construct(self,x):
        out=self._conv(x)
        return out