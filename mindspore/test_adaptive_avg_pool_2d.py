# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import mindspore as ms
import torch


test_shape = [1,1,7,7]
out_size = (4,4)

input_arr = np.random.random(size=test_shape)
torch_in = torch.FloatTensor(input_arr)
torch_p = torch.nn.AdaptiveAvgPool2d(out_size)
torch_out = torch_p(torch_in)

def compute_kernel_size(inp_shape, output_size):
    if len(inp_shape) == 4:
        input_h, input_w = inp_shape[2], inp_shape[3]
    else:
        raise ValueError("input must has 4 dim, but got {}.".format(len(inp_shape)))
    output_size = [inp_shape[-2 + i] if output_size[i] == None else output_size[i] for i in range(2)]
    stride_h = input_h // output_size[0]
    stride_w = input_w // output_size[1]
    kernel_h = input_h - (output_size[0]-1)*stride_h
    kernel_w = input_w - (output_size[1]-1)*stride_w
    return (kernel_h, kernel_w), ( stride_h, stride_w)

kernel_size, stride = compute_kernel_size(test_shape, out_size)
ms_p = ms.nn.AvgPool2d(kernel_size, stride)
ms_in = ms.Tensor(input_arr.astype("float32"))
ms_out = ms_p(ms_in)
