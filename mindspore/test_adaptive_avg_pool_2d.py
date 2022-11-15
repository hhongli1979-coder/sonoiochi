# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import mindspore as ms
import torch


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


def start_index(a,b,c):
    return int(np.floor(1.0*a*c/b))


def end_index(a,b,c):
    return int(np.ceil(1.0*(a+1)*c/b))


def get_index_list(size1, size2):
    res = list()
    for ih_index in range(size1):
        startH=start_index(ih_index, size1, size2)
        endH=end_index(ih_index, size1, size2)
        res.append([startH, endH])
    return res


def gen_assist_matrix(index_list, input_size, output_size, is_left=True):
    if is_left:
        assist_matrix = [[0] * input_size for row in range(output_size)]
    else:
        assist_matrix = [[0] * output_size for row in range(input_size)]
        
    for i in range(output_size):
        param = index_list[i][1] - index_list[i][0]
        for j in range(index_list[i][0], index_list[i][1]):
            if is_left:
                assist_matrix[i][j] = 1.0
            else:
                assist_matrix[j][i] = 1.0
    return assist_matrix


def gen_mul_weight(h_index_list, w_index_list, output_hw, input_hw, NC):
    h_out = output_hw[0]
    w_out = output_hw[1]
    h_in = input_hw[0]
    w_in = input_hw[1]

    assist_matrix = np.ones([NC[0],NC[1],h_out,w_out])
    
    for i in range(output_hw[0]):
        param_h = h_index_list[i][1] - h_index_list[i][0]
        for j in range(output_hw[1]):
            param_w = w_index_list[j][1] - w_index_list[j][0]

            for n in range(NC[0]):
                for c in range(NC[1]):
                    assist_matrix[n][c][i][j] = 1.0 / (param_h*param_w)

    return assist_matrix


def numpy_adaptive_avg_pool_2d(input_data, output_hw):
    input_shape = input_data.shape
    n,c,h,w = input_shape[0],input_shape[1],input_shape[2],input_shape[3]
    h_index = get_index_list(output_hw[0],h)
    w_index = get_index_list(output_hw[1],w)
    left_matrix = gen_assist_matrix(h_index,h,output_hw[0],True)
    right_matrix = gen_assist_matrix(w_index,w,output_hw[1],False)
    res_1 = np.matmul(input_data,right_matrix)
    res_2 = np.matmul(left_matrix,res_1)
    mul_weight = gen_mul_weight(h_index,w_index,output_hw,[h,w],[n,c])
    res_3 = res_2 * mul_weight

    return res_3


if __name__ == '__main__':

    test_shape = [1,1,7,7]
    out_size = (8,8)

    input_arr = np.random.random(size=test_shape)
    torch_in = torch.FloatTensor(input_arr)
    torch_p = torch.nn.AdaptiveAvgPool2d(out_size)
    torch_out = torch_p(torch_in)
    # kernel_size, stride = compute_kernel_size(test_shape, out_size)
    # ms_p = ms.nn.AvgPool2d(kernel_size, stride)
    # ms_in = ms.Tensor(input_arr.astype("float32"))
    np_out = numpy_adaptive_avg_pool_2d(input_arr,out_size)
    print(np.allclose(np_out,torch_out,0.01,0.01))