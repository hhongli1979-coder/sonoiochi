# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.operations import _grad_ops as G
from mindspore.ops import composite as C


class NetSparseSlice(nn.Cell):
    def __init__(self):
        super(NetSparseSlice, self).__init__()
        self.sparse_slice = P.SparseSlice()
    
    def construct(self, indices, values, shape, start, size):
        return self.sparse_slice(indices, values, shape, start, size)


class Grad(nn.Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.grad = C.GradOperation(get_all=True, sens_param=True)
        self.network = network
        self.print = P.Print()

    def construct(self, indices, values, shape, start, size, dout):
        gout = self.grad(self.network)(indices, values, shape, start, size, dout)
        return gout


def test_net_grad():
    input_indices = Tensor(np.array([[0, 1], [1, 2], [1, 3], [2, 2]]).astype(np.int64))
    input_values = Tensor(np.array([1, 2, 3, 4]).astype(np.int64))
    input_shape = Tensor(np.array([3, 4]).astype(np.int64))
    input_start = Tensor(np.array([0, 1]).astype(np.int64))
    input_size = Tensor(np.array([2, 3]).astype(np.int64))
    dout = (Tensor(np.array([[0, 1], [1, 2], [1, 3]]).astype(np.int64)), Tensor(np.array([1, 2, 3]).astype(np.int64)), Tensor(np.array([2, 3]).astype(np.int64))) 
    grad = Grad(NetSparseSlice())
    output = grad(input_indices, input_values, input_shape, input_start, input_size, dout)
    output_indices_shape = output[0].shape
    output_values_shape = output[1].shape
    output_shape_shape = output[2].shape

    assert np.all((4,2) == output_indices_shape)
    assert np.all((4,) == output_values_shape)
    assert np.all((2,) == output_shape_shape)


def test_net():
    input_indices = Tensor(np.array([[0, 1], [1, 2], [1, 3], [2, 2]]).astype(np.int64))
    input_values = Tensor(np.array([1, 2, 3, 4]).astype(np.int64))
    input_shape = Tensor(np.array([3, 4]).astype(np.int64))
    input_start = Tensor(np.array([0, 1]).astype(np.int64))
    input_size = Tensor(np.array([2, 3]).astype(np.int64))
    sparseslice = NetSparseSlice()
    output = sparseslice(input_indices, input_values, input_shape, input_start, input_size)
    output_indices = output[0].shape
    output_values = output[1].shape
    output_shape = output[2].shape

    assert np.all((3, 2) == output_indices)
    assert np.all((3,) == output_values)
    assert np.all((2,) == output_shape)
