import numpy as np
from mindspore import Tensor
import mindspore.ops as ops
import mindspore.nn as nn
import mindspore.context as context
from numpy.core.fromnumeric import size, transpose
from mindspore.nn import Cell
import mindspore.common.dtype as mstype

import random
random.seed(0)
import os
import sys

context.set_context(device_target="GPU", device_id=2, mode=context.GRAPH_MODE)
# context.set_context(save_graphs=True)
context.set_context(enable_graph_kernel=True, graph_kernel_flags="--enable_cluster_ops=BatchMatMul,MatMul")
# context.set_context(enable_graph_kernel=True, graph_kernel_flags="--enable_cluster_ops=BatchMatMul,MatMul,Conv2D")

def generate_channel_wise_mask(weight_shape, sparsity_ratio):
  mask = np.ones(weight_shape, dtype=bool)
  
  IC = weight_shape[3]
  choice_num = int(IC * sparsity_ratio) // 16 * 16
  if choice_num == 0:
      index = []
  else:
      index = np.random.choice(IC, choice_num, replace=False)
  mask[:, :, :, index] = 0
  real_sparsity_ratio = choice_num / IC
  print('real sparsity = {}'.format(real_sparsity_ratio))
  return mask, real_sparsity_ratio

dtype = np.float16
B = 16
size = 7
IC = 128
OC = 128
kernel_size = 3
stride = 1
# pad = 1
pad = 0
pads = (pad,) * 4
strides = (stride,) * 2
sparsity_pattern = 'channel_wise'
sparsity_ratio = 0.9
IH = IW = size
KH = KW = kernel_size
OH = (IH + pads[0] + pads[1] - KH) // strides[0] + 1
OW = (IW + pads[2] + pads[3] - KW) // strides[1] + 1
input_shape = (B, IH, IW, IC)
weight_shape = (OC, KH, KW, IC)
output_shape = (B, OH, OW, OC)

dense_conv = nn.Conv2d(IC, OC, (KH, KW), stride, pad_mode='pad', padding=pad, data_format='NHWC', weight_dtype=mstype.float16)
# dense_conv = nn.Conv2d(IC, OC, (KH, KW), stride, pad_mode='pad', padding=pad, data_format='NHWC')
weight_mask, real_sparsity_ratio = generate_channel_wise_mask(dense_conv.weight.shape, sparsity_ratio)
dense_conv.weight = Tensor(weight_mask) * dense_conv.weight
# input_mask = np.ones(input_shape[1:], dtype=bool)
# output_mask = np.ones(output_shape[1:], dtype=bool)

sparse_conv = nn.layer.sparse.SparseConv2D(dense_conv, size, weight_mask=Tensor(weight_mask), sparsity_pattern=sparsity_pattern, fuse_pad=False)
# sparse_conv2 = nn.layer.sparse.SparseConv2D(dense_conv, size, weight_mask=Tensor(weight_mask), sparsity_pattern=sparsity_pattern, fuse_pad=True)

input_np = np.random.randint(3, size=input_shape).astype(dtype)
input_np = Tensor(input_np)

output_dense = dense_conv(input_np)
print(f'output_dense.shape={output_dense.shape}')
output_sparse = sparse_conv(input_np)
print(f'output_sparse.shape={output_sparse.shape}')
np.testing.assert_allclose(output_dense.asnumpy(), output_sparse.asnumpy(), rtol=1e-3)

# output_sparse2 = sparse_conv2(input_np)
# print(f'output_sparse2.shape={output_sparse2.shape}')
# np.testing.assert_allclose(output_dense.asnumpy(), output_sparse2.asnumpy(), rtol=1e-3)