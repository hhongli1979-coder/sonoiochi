from mindspore.common.tensor import Tensor
import mindspore.ops as ops
import mindspore.context as context
from ..cell import Cell
import mindspore.common.dtype as mstype
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
import mindspore.nn as nn
import numpy as np

class SparseConv2D(Cell):
  def __init__(self,
              raw_cnn_cell,
              size,
              input_mask=None,
              weight_mask=None,
              output_mask=None,
              sparsity_pattern='random',
              fuse_pad=False):
    super(SparseConv2D, self).__init__()
    self.raw_cnn_cell = raw_cnn_cell
    self.data_format = raw_cnn_cell.data_format
    self.kernel_size = raw_cnn_cell.kernel_size
    self.pads = raw_cnn_cell.padding
    self.strides = raw_cnn_cell.stride
    self.out_channel = raw_cnn_cell.out_channels
    self.in_channel = raw_cnn_cell.in_channels
    self.in_size = size
    self.fuse_pad = fuse_pad
    
    if self.data_format != 'NHWC':
      raise ValueError(f'{self.name} only support NHWC data format!')
    if isinstance(self.kernel_size, int):
      self.kernel_size = (self.kernel_size,) * 2
    if isinstance(self.strides, int):
      self.strides = (self.strides,) * 2
    if isinstance(self.pads, int):
      self.pads = (self.pads, ) * 4
    if isinstance(self.pads, int):
      self.pads = (self.pads,) * 4
    if isinstance(self.in_size, int):
      self.in_size = (self.in_size,) * 2
    
    out_height = (self.in_size[0] + self.pads[0] + self.pads[1] - self.kernel_size[0]) // self.strides[0] + 1
    out_width = (self.in_size[1] + self.pads[2] + self.pads[3] - self.kernel_size[1]) // self.strides[1] + 1
    self.out_size = (out_height, out_width)

    self.need_pad_ = self.pads[0] != 0 or self.pads[1] != 0 or self.pads[2] != 0 or self.pads[3] != 0  
    self.pad_op = ops.Pad(((0, 0), (self.pads[0], self.pads[1]), (self.pads[2], self.pads[3]), (0, 0)))

    self.sparsity_pattern = sparsity_pattern
    if input_mask != None or weight_mask == None or output_mask != None:
      raise ValueError(f'{self.name} only support weight_mask!')
    
    self.weight_mask = weight_mask
    self.input_mask = Tensor(np.ones((self.in_size[0]+self.pads[0]+self.pads[1], self.in_size[1]+self.pads[2]+self.pads[3], self.in_channel), dtype=bool))
    self.output_mask = Tensor(np.ones((self.out_size[0], self.out_size[1], self.out_channel), dtype=bool))
    self.weight = Parameter(self.squeeze_weight(), name='weight')
    
    if(sparsity_pattern == 'dense'):
      self.conv2d = raw_cnn_cell
    else:
      if self.fuse_pad:
        pads = self.pads
      else:
        pads = (0, 0, 0, 0)
      self.conv2d = ops.SparseConv2D(self.out_channel, 
                                    self.kernel_size, 
                                    self.input_mask, 
                                    self.weight_mask, 
                                    self.output_mask, 
                                    self.strides, 
                                    pads,
                                    self.data_format, 
                                    self.sparsity_pattern, 
                                    True)
  
  def squeeze_weight(self):
    weight_mask = self.weight_mask.asnumpy()
    weight_np = self.raw_cnn_cell.weight.asnumpy()
    weight_np_squeeze = None
    if self.sparsity_pattern == 'filter_wise':
      index = []
      for i in range(weight_np.shape[0]):
        if np.all(weight_mask[i, :, :, :] == 0):
          continue
        index.append(i)
      weight_np_squeeze = weight_np[index, :, :, :]
    elif self.sparsity_pattern == 'channel_wise':
      index = []
      for i in range(weight_np.shape[3]):
        if np.all(weight_mask[:, :, :, i] == 0):
          continue
        index.append(i)
      
      weight_np_squeeze = weight_np[:, :, :, index]
    elif self.sparsity_pattern == 'pcnn':
      oc, kh, kw, ic = weight_np.shape
      weight_np = np.reshape(weight_np, (oc, kh*kw, 1, ic))
      weight_mask_tmp = np.reshape(weight_mask, (oc, kh*kw, 1, ic))
      index = []
      for i in range(kh*kw):
        if np.all(weight_mask_tmp[:, i, :, :] == 0):
          continue
        index.append(i)
      weight_np_squeeze = weight_np[:, index, :, :]
    else:
      weight_np_squeeze = weight_np.copy()
    
    return Tensor(weight_np_squeeze)
  
  def construct(self, x):
    if(self.need_pad_ and not self.fuse_pad):
      # x = self.pad_op(x, self.paddings, self.pad_value)
      x = self.pad_op(x)
    x = self.conv2d(x, self.weight)
    return x