import mindspore.nn as nn
import mindspore
import numpy as np
from mindspore import Tensor
import mindspore.ops.operations as P
import time

OPS = {
  'none' : lambda C, stride, affine: Zero(stride),
  'avg_pool_3x3' : lambda C, stride, affine: nn.AvgPool2d(3, stride=stride, pad_mode='same'),
  'max_pool_3x3' : lambda C, stride, affine: nn.MaxPool2d(3, stride=stride, pad_mode='same'),
  'skip_connect' : lambda C, stride, affine: Identity() if stride == 1 else FactorizedReduce(C, C, affine=affine),
  'sep_conv_3x3' : lambda C, stride, affine: SepConv(C, C, 3, stride, 1, affine=affine),
  'sep_conv_5x5' : lambda C, stride, affine: SepConv(C, C, 5, stride, 2, affine=affine),
  'sep_conv_7x7' : lambda C, stride, affine: SepConv(C, C, 7, stride, 3, affine=affine),
  'dil_conv_3x3' : lambda C, stride, affine: DilConv(C, C, 3, stride, 2, 2, affine=affine),
  'dil_conv_5x5' : lambda C, stride, affine: DilConv(C, C, 5, stride, 4, 2, affine=affine),
  'conv_7x1_1x7' : lambda C, stride, affine: nn.Sequential(
    nn.ReLU(),
    nn.Conv2d(C, C, (1,7), stride=(1, stride), padding=(0, 3), has_bias=False,pad_mode='pad'),
    nn.Conv2d(C, C, (7,1), stride=(stride, 1), padding=(3, 0), has_bias=False,pad_mode='pad'),
    nn.BatchNorm2d(C, affine=affine)
    ),
}

class ReLUConvBN(nn.Cell):

  def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
    super(ReLUConvBN, self).__init__()
    self.op = nn.SequentialCell([
      nn.ReLU(),
      nn.Conv2d(C_in, C_out, kernel_size, stride=stride, padding=padding, has_bias=False,pad_mode='pad'),
      nn.BatchNorm2d(C_out, affine=affine)
    ])

  def construct(self, x):
    return self.op(x)

class DilConv(nn.Cell):
    
  def __init__(self, C_in, C_out, kernel_size, stride, padding, dilation, affine=True):
    super(DilConv, self).__init__()
    self.dilation=dilation
    self.C_in=C_in
    self.op = nn.SequentialCell([
      nn.ReLU(),
      #nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, group=C_in, has_bias=False,pad_mode='pad'),
      nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding//2,  group=C_in, has_bias=False,pad_mode='pad'),
      nn.Conv2d(C_in, C_out, kernel_size=1, padding=0, has_bias=False,pad_mode='pad'),
      nn.BatchNorm2d(C_out, affine=affine),
      ])

  def construct(self, x):
    return self.op(x)


class SepConv(nn.Cell):
    
  def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
    super(SepConv, self).__init__()
    self.op = nn.SequentialCell([
      nn.ReLU(),
      nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding, group=C_in, has_bias=False,pad_mode='pad'),
      nn.Conv2d(C_in, C_in, kernel_size=1, padding=0, has_bias=False,pad_mode='pad'),
      nn.BatchNorm2d(C_in, affine=affine),
      nn.ReLU(),
      nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=1, padding=padding, group=C_in, has_bias=False,pad_mode='pad'),
      nn.Conv2d(C_in, C_out, kernel_size=1, padding=0, has_bias=False,pad_mode='pad'),
      nn.BatchNorm2d(C_out, affine=affine),
      ])

  def construct(self, x):
    return self.op(x)


class Identity(nn.Cell):

  def __init__(self):
    super(Identity, self).__init__()
    self.test_conv=nn.Conv2d(3,3,3)
    self.test_conv.weight.name+='_'+str(time.time())

  def forward(self, x):
    return self.test_conv(x)

'''
class Zero(nn.Module):

  def __init__(self, stride):
    super(Zero, self).__init__()
    self.stride = stride

  def forward(self, x):
    if self.stride == 1:
      return x.mul(0.)
    return x[:,:,::self.stride,::self.stride].mul(0.)
'''

class Zero(nn.Cell):

  def __init__(self, stride):
    super(Zero, self).__init__()
    self.stride = stride
    
  def construct(self, x):
    n, c, h, w = x.shape
    h //= self.stride
    w //= self.stride
    padding = Tensor(np.zeros(shape=(n, c, h, w)),dtype=mindspore.float32)
    return padding    

class FactorizedReduce(nn.Cell):

  def __init__(self, C_in, C_out, affine=True):
    super(FactorizedReduce, self).__init__()
    assert C_out % 2 == 0
    self.relu = nn.ReLU()
    self.concat=P.Concat(axis=1)
    self.conv_1 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, padding=0, has_bias=False,pad_mode='pad')
    self.conv_2 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, padding=0, has_bias=False,pad_mode='pad') 
    self.bn = nn.BatchNorm2d(C_out, affine=affine)

  def construct(self, x):
    x = self.relu(x)
    out = self.concat((self.conv_1(x), self.conv_2(x[:,:,1:,1:])))
    out = self.bn(out)
    return out

