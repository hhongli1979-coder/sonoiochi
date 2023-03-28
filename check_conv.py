import numpy as np
from mindspore import Tensor
import mindspore.ops as ops
import mindspore.context as context
from numpy.core.fromnumeric import size, transpose
from mindspore.nn import Cell
import random
random.seed(0)
import os
import sys

from mindspore.profiler import Profiler
context.set_context(device_target="GPU", device_id=2, mode=context.GRAPH_MODE)
# context.set_context(save_graphs=True)
context.set_context(enable_graph_kernel=True, graph_kernel_flags="--enable_cluster_ops=BatchMatMul,MatMul,Conv2D")
# context.set_context(enable_graph_kernel=True, graph_kernel_flags="--enable_cluster_ops=BatchMatMul,MatMul")
profiler = Profiler()



import csv
def Print_Result():
  # 读取csv至字典
  csvFile = open("./data/profiler/gpu_activity_data_1.csv", "r")
  reader = csv.reader(csvFile)

  # 建立空字典
  dense_time = 0
  sparse_time = 0
  reduce_time = 0 
  for item in reader:
      # 忽略第一行
      if reader.line_num == 1:
          continue
      if "Fused_Conv2D_fusion" in item[0]:
          dense_time += float(item[8])
      elif "Fused_SparseConv2D_Kernel" in item[0]:
          sparse_time += float(item[8])
      elif  "Fused_ReduceSum_Kernel" in item[0]:
          sparse_time += float(item[8])
          reduce_time += float(item[8])
      else:
          print("{} is strange ops".format(item[0]))
      
  csvFile.close()
  return dense_time, sparse_time
  # print("{:<3d}, {:<6d}, {:<6d}, {:<6d} : dense_time is {:.2f}, sparse_time is {:.2f}, "
  #         "reduce_time is {:.2f}".format(B,M,N,K,dense_time, sparse_time, reduce_time))

def GetTotalTime():
  csvFile = open("./data/profiler/gpu_activity_data_2.csv", "r")
  reader = csv.reader(csvFile)
  total_time = 0
  for item in reader:
    # 忽略第一行
    if reader.line_num == 1:
        continue
    total_time += float(item[7])
  csvFile.close()
  return total_time

def totuple(arr_np):
  t = tuple(arr_np.reshape(1, -1)[0])
  return tuple(map(bool, t))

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
  

def generate_filter_wise_mask(weight_shape, sparsity_ratio):
  mask = np.ones(weight_shape, dtype=bool)
  
  OC = weight_shape[0]
  choice_num = int(OC * sparsity_ratio) // 16 * 16
  if choice_num == 0:
      index = []
  else:
      index = np.random.choice(OC, choice_num, replace=False)
  mask[index, :, :, :] = 0
  real_sparsity_ratio = choice_num / OC
  print('real sparsity = {}'.format(real_sparsity_ratio))
  return mask, real_sparsity_ratio

def generate_pcnn_mask(weight_shape, sparsity_ratio):
  mask = np.ones(weight_shape, dtype=bool)
  
  KH = weight_shape[1]
  KW = weight_shape[2]
  choice_num = int(KH * KW * sparsity_ratio)
  real_sparsity_ratio = choice_num / (KH * KW)
  print('real sparsity = {}'.format(real_sparsity_ratio))
  if choice_num == 0:
      index = []
  else:
      index = np.random.choice(KH * KW, choice_num, replace=False)
  
  mask = np.reshape(mask, (weight_shape[0], KH*KW, weight_shape[3]))
  mask[:, index, :] = 0
  mask = np.reshape(mask, weight_shape)
  return mask, real_sparsity_ratio

def generate_balanced_mask(weight_shape, m, n):
  '''choise m values from continuous n values in the channel-dim to set 0'''
  mask = np.ones(weight_shape, dtype=bool)
  
  OC, KH, KW, IC = weight_shape
  if n > IC:
    return mask, 0
  if(n <= IC and IC % n != 0):
    raise ValueError(f'for balanced m:n pattern, IC should be divisible by n, while get IC={IC} and n={n}')
  
  mask = np.reshape(mask, (OC, KH*KW*IC//n, n))
  for i in range(KH*KW*IC//n):
    index = np.random.choice(n, m, replace=False)
    mask[:, i, index] = 0
  mask = np.reshape(mask, weight_shape)
  return mask, m / n

def test_weight_space(B, size, IC, OC, kernel_size, stride, pad, sparsity_pattern, sparsity_ratio):
  print('prepare data ...')
  # dtype = np.float32
  dtype = np.float16
  data_format = 'NHWC'
  # data_format = 'NCHW'
  # sparsity_pattern = 'channel_wise'
  # sparsity_pattern = 'filter_wise'
  # sparsity_pattern = 'pcnn'
  # sparsity_pattern = "dense"
  # sparsity_ratio = 0.95
  
  # B = 16
  IH = IW = size
  # IC = IC
  KH = KW = kernel_size
  # OC = 64
  
  # pads = (1, 1, 1, 1)
  pads = (pad,) * 4
  strides = (stride,) * 2
  
  OH = (IH + pads[0] + pads[1] - KH) // strides[0] + 1
  OW = (IW + pads[2] + pads[3] - KW) // strides[1] + 1
  
  if data_format == 'NHWC':
    input_shape = (B, IH, IW, IC)
    weight_shape = (OC, KH, KW, IC)
    output_shape = (B, OH, OW, OC)

  
  input_mask = np.ones(input_shape[1:], dtype=bool)
  
  if sparsity_pattern == 'channel_wise':
    weight_mask, real_sparsity_ratio = generate_channel_wise_mask(weight_shape, sparsity_ratio)
  elif sparsity_pattern == 'filter_wise':
    weight_mask, real_sparsity_ratio = generate_filter_wise_mask(weight_shape, sparsity_ratio)
  elif sparsity_pattern == 'pcnn':
    weight_mask, real_sparsity_ratio = generate_pcnn_mask(weight_shape, sparsity_ratio)
  elif sparsity_pattern == 'balanced':
    n = 16
    m = int(n * sparsity_ratio)
    weight_mask, real_sparsity_ratio = generate_balanced_mask(weight_shape, m, n)
  else:
    real_sparsity_ratio = 0.0
    weight_mask = np.ones(weight_shape, dtype=bool)
    
  output_mask = np.ones(output_shape[1:], dtype=bool)
  # weight_mask = generate_pattern_wise_mask(weight_shape, 0.5)
  # print(weight_mask.astype(int))
  # exit()
  
  
  input_np = np.random.randint(3, size=input_shape).astype(dtype)
  weight_np = np.random.randint(3, size=weight_shape).astype(dtype)
  
  input_np[:,np.logical_not(input_mask)] = 0
  weight_np[np.logical_not(weight_mask)] = 0
  
  def squeeze_data(weight_np, input_np, weight_mask, sparsity_pattern):
    if sparsity_pattern == 'filter_wise':
      index = []
      for i in range(weight_np.shape[0]):
        if np.all(weight_mask[i, :, :, :] == 0):
          continue
        index.append(i)
      weight_np_squeeze = weight_np[index, :, :, :]
      input_np_squeeze = input_np
    elif sparsity_pattern == 'channel_wise':
      index = []
      for i in range(weight_np.shape[3]):
        if np.all(weight_mask[:, :, :, i] == 0):
          continue
        index.append(i)
      
      weight_np_squeeze = weight_np[:, :, :, index]
      input_np_squeeze = input_np[:, :, :, index]
    elif sparsity_pattern == 'pcnn':
      oc, kh, kw, ic = weight_np.shape
      weight_np = np.reshape(weight_np, (oc, kh*kw, 1, ic))
      weight_mask_tmp = np.reshape(weight_mask, (oc, kh*kw, 1, ic))
      index = []
      for i in range(kh*kw):
        if np.all(weight_mask_tmp[:, i, :, :] == 0):
          continue
        index.append(i)
      weight_np_squeeze = weight_np[:, index, :, :]
      # TODO: how to squeeze input_np?
      input_np_squeeze = input_np
    elif sparsity_pattern == 'balanced':
      oc, kh, kw, ic = weight_np.shape
      weight_np = np.reshape(weight_np, (-1, 16))
      weight_mask_tmp = np.reshape(weight_mask, (-1, 16))
      weight_np_squeeze = []
      for i in range(weight_mask_tmp.shape[0]):
        index = []
        for j in range(16):
          if weight_mask_tmp[i][j]:
            index.append(j)
        weight_np_squeeze.append(weight_np[i][index])
      weight_np_squeeze = np.array(weight_np_squeeze)
      weight_np_squeeze = np.reshape(weight_np_squeeze, (oc, kh, kw, -1))
      input_np_squeeze = input_np
    else:
      weight_np_squeeze = weight_np
      input_np_squeeze = input_np
    return weight_np_squeeze, input_np_squeeze
      # squeeze_out_channel = np.sum(weight_mask[:, 0, 0, 0])
      # squeeze_weight_np = np.empty((squeeze_out_channel, kh, kw, ic), dtype=weight_np.dtype)
  
  weight_np_squeeze, input_np_squeeze = squeeze_data(weight_np, input_np, weight_mask, sparsity_pattern)
  # print(weight_np)
  # print('-----------------')
  # print(weight_np_squeeze)
  # return 
  
  input_np = Tensor(input_np)
  weight_np = Tensor(weight_np)
  weight_np_squeeze = Tensor(weight_np_squeeze)
  input_np_squeeze = Tensor(input_np_squeeze)
  
  print('start run SparseConv2D...')
  
  def run_sparse_conv2d(input_np, weight_np):
    context.set_context(graph_kernel_flags="--enable_cluster_ops=BatchMatMul,MatMul,Conv2D")
    sparse_conv2d = ops.SparseConv2D(
      weight_np.shape[0], 
      (weight_np.shape[1], weight_np.shape[2]),
      Tensor(input_mask), 
      Tensor(weight_mask),
      Tensor(output_mask),
      strides=tuple(strides),
      pads=tuple(pads),
      data_format='NHWC',
      sparsity_pattern=sparsity_pattern,
      squeeze_weight=False
    )

    class SparseConv2DCell(Cell):
      def __init__(self):
        super(SparseConv2DCell, self).__init__()
        self.conv = sparse_conv2d
      def construct(self, x, y):
        return self.conv(x, y)

    O_conv_sparse = SparseConv2DCell()(input_np, weight_np).asnumpy()
    O_conv_sparse[:,np.logical_not(output_mask)] = 0
    print("run SparseConv2D ends")
    return O_conv_sparse
  
  def run_sparse_conv2d_squeeze(input_np, weight_np_squeeze):
    context.set_context(graph_kernel_flags="--enable_cluster_ops=BatchMatMul,MatMul,Conv2D")
    class SparseConv2DCell(Cell):
      def __init__(self):
        super(SparseConv2DCell, self).__init__()
        self.conv = ops.SparseConv2D(
                          OC,
                          (KW, KH),
                          Tensor(input_mask), 
                          Tensor(weight_mask),
                          Tensor(output_mask),
                          strides=tuple(strides),
                          pads=tuple(pads),
                          data_format='NHWC',
                          sparsity_pattern=sparsity_pattern,
                          squeeze_weight=True
                        )
      def construct(self, x, y):
        return self.conv(x, y)

    O_conv_sparse = SparseConv2DCell()(input_np, weight_np_squeeze).asnumpy()
    O_conv_sparse[:,np.logical_not(output_mask)] = 0
    print("run SparseConv2D (weight_squeeze=True) ends")
    return O_conv_sparse
  
  def run_akg_conv2d(input_np, weight_np):
    context.set_context(graph_kernel_flags="--enable_cluster_ops=BatchMatMul,MatMul,Conv2D")
    class Conv2DCell(Cell):
      def __init__(self):
        super(Conv2DCell, self).__init__()
        self.pad = ops.Pad(((0, 0), (pads[0], pads[1]), (pads[2], pads[3]), (0, 0)))
        self.conv = ops.Conv2D(out_channel=weight_np.shape[0], kernel_size=(weight_np.shape[1], weight_np.shape[2]), stride=strides, data_format=data_format)
      def construct(self, x, y):
        if(pad > 0):
          x = self.pad(x)
        return self.conv(x, y)
    O_conv_akg = Conv2DCell()(input_np, weight_np).asnumpy()
    O_conv_akg[:,np.logical_not(output_mask)] = 0
    return O_conv_akg
  
  def run_cudnn_conv2d(input_np, weight_np):
    context.set_context(graph_kernel_flags="")
    class Conv2DCell(Cell):
      def __init__(self):
        super(Conv2DCell, self).__init__()
        self.conv = ops.Conv2D(out_channel=weight_np.shape[0], kernel_size=(weight_np.shape[1], weight_np.shape[2]), stride=strides, pad=pads, data_format=data_format, pad_mode='pad')
      def construct(self, x, y):
        return self.conv(x, y)
    O_conv_cudnn = Conv2DCell()(input_np, weight_np).asnumpy()
    O_conv_cudnn[:,np.logical_not(output_mask)] = 0
    return O_conv_cudnn
  
  def run_batch_matmul_akg(input_np, weight_np):
    context.set_context(graph_kernel_flags="--enable_cluster_ops=BatchMatMul,MatMul,Conv2D")
    class BatchMatMulCell(Cell):
      def __init__(self):
        super(BatchMatMulCell, self).__init__()
        self.batch_matmul = ops.BatchMatMul(transpose_a=False, transpose_b=True)
      def construct(self, x, y):
        return self.batch_matmul(x, y)
      
    oc, kh, kw, ic = weight_np.shape
    m = (OH*OW + 16 - 1) // 16 * 16
    n = (oc + 16 - 1) // 16 * 16
    k = (kh*kw*ic + 16 - 1) // 16 * 16
    new_input_shape = (B, m, k)
    new_weight_shape = (B, n, k)
    new_input_np = np.random.randint(2, size=new_input_shape).astype(dtype)
    new_weight_np = np.random.randint(2, size=new_weight_shape).astype(dtype)
    new_input_np = Tensor(new_input_np)
    new_weight_np = Tensor(new_weight_np)

    O_batch_matmul = BatchMatMulCell()(new_input_np, new_weight_np).asnumpy()
    return O_batch_matmul
  
  def run_batch_matmul_cudnn(input_np, weight_np):
    context.set_context(graph_kernel_flags="")
    class BatchMatMulCell(Cell):
      def __init__(self):
        super(BatchMatMulCell, self).__init__()
        self.batch_matmul = ops.BatchMatMul(transpose_a=False, transpose_b=True)
      def construct(self, x, y):
        return self.batch_matmul(x, y)
      
    oc, kh, kw, ic = weight_np.shape
    m = (OH*OW + 16 - 1) // 16 * 16
    n = (oc + 16 - 1) // 16 * 16
    k = (kh*kw*ic + 16 - 1) // 16 * 16
    new_input_shape = (B, m, k)
    new_weight_shape = (B, n, k)
    new_input_np = np.random.randint(2, size=new_input_shape).astype(dtype)
    new_weight_np = np.random.randint(2, size=new_weight_shape).astype(dtype)
    new_input_np = Tensor(new_input_np)
    new_weight_np = Tensor(new_weight_np)

    O_batch_matmul = BatchMatMulCell()(new_input_np, new_weight_np)
    return O_batch_matmul
    
    
  if sparsity_pattern == 'akg_dense':
    O_conv_akg = run_akg_conv2d(input_np, weight_np)
  elif sparsity_pattern == 'cudnn_dense':
    O_conv_cudnn = run_cudnn_conv2d(input_np, weight_np)
  else:
  # O_conv_sparse = run_sparse_conv2d(input_np, weight_np)
    O_conv_sparse_squeeze = run_sparse_conv2d_squeeze(input_np, weight_np_squeeze)
  # O_conv_cudnn = run_cudnn_conv2d(input_np, weight_np)
  # run_batch_matmul_cudnn(input_np, weight_np)
  # run_batch_matmul_akg(input_np, weight_np)
  # run_batch_matmul_akg(input_np_squeeze, weight_np_squeeze)
  
  
  # O_conv_cudnn_squeeze = run_cudnn_conv2d(input_np_squeeze, weight_np_squeeze)
  # O_conv_akg_squueze = run_akg_conv2d(input_np_squeeze, weight_np_squeeze)

  # np.testing.assert_allclose(O_conv_cudnn, O_conv_cudnn_squeeze, rtol=1e-3)
  # np.testing.assert_allclose(O_conv_cudnn, O_conv_akg_squueze, rtol=1e-3)
  # np.testing.assert_allclose(O_conv_cudnn, O_conv_akg, rtol=1e-3)
  # np.testing.assert_allclose(O_conv_cudnn, O_conv_sparse, rtol=1e-3)
  # print(O_conv_sparse_squeeze)
  # print('-----------')
  # print(O_conv_cudnn)
  # np.testing.assert_allclose(O_conv_sparse_squeeze, O_conv_akg, rtol=1e-3)
  # np.testing.assert_allclose(O_conv_sparse, O_conv_akg, rtol=1e-3)
  # print('Result Correct!')
  profiler.analyse()
  # dense_time, sparse_time = Print_Result()
  total_time = GetTotalTime()
  print('total_time = ', total_time)
  
  def save_result_to_csv():
    file_name = 'cnn_profile_result.csv'
    if not os.path.exists(file_name):
      head = ["B", "IH", "IW", "OC", "IC", "KH", "KW", "stride", "pad", "sparsity_pattern", "sparsity_ratio", "total_time"]
      with open(file_name, 'w') as f:
        csv_write = csv.writer(f)
        csv_write.writerow(head)
    with open(file_name, 'a+') as f:
      csv_write = csv.writer(f)
      data = [B, IH, IW, OC, IC, KH, KW, stride, pad, sparsity_pattern, real_sparsity_ratio, total_time]
      csv_write.writerow(data)
  
  save_result_to_csv()
    
  
  # print('dense_tim={}, sparse_time={}'.format(dense_time, sparse_time))

B = 16
size = 32
IC = 128
OC = 128
kernel_size = 3
stride = 1
pad = 1
sparsity_pattern = 'channel_wise'
sparsity_ratio = 0.9
test_weight_space(B, size, IC, OC, kernel_size, stride, pad, sparsity_pattern, sparsity_ratio)
  
if __name__ == '__main__':
  # B, size, IC, OC, kernel_size, stride, pad, sparsity_pattern, sparsity_ratio
  argv = sys.argv[1:]
  real_argv = [int(argv[0]),
               int(argv[1]),
               int(argv[2]),
               int(argv[3]),
               int(argv[4]),
               int(argv[5]),
               int(argv[6]),
               str(argv[7]),
               float(argv[8])]
  print('real_argv=', real_argv)
  # test_weight_space(*real_argv)
  
  