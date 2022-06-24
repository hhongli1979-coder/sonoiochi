# Copyright 2022 Huawei Technologies Co., Ltd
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
import pytest
import torch
import mindspore.context as context
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as P
import mindspore.ops.operations._grad_ops as G
from mindspore.ops.composite import GradOperation

class Grad(Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.grad = GradOperation(get_all = False, sens_param = False)
        self.network = network
    
    def construct(self, input):
        gout = self.grad(self.network)(input)
        return gout


class Median(Cell):
    def __init__(self, global_median, axis, keep_dims):
        super().__init__()
        self.global_median = global_median
        self.axis = axis
        self.keep_dims = keep_dims
        self.median = P.Median(self.global_median, self.axis, self.keep_dims)

    def construct(self, x):
        return self.median(x)


class MedianGrad(Cell):
    def __init__(self, global_median, axis, keep_dims):
        super().__init__()
        self.global_median = global_median
        self.axis = axis
        self.keep_dims = keep_dims
        self.median_grad = G.MedianGrad(self.global_median, self.axis, self.keep_dims)

    def construct(self, dy, x, y, indices):
        return self.median_grad(dy, x, y, indices)


class MedianFactory():
    def __init__(self, input_shape, global_median, axis=0, keep_dims=False, dtype=np.float32):
        super().__init__()
        self.dtype = dtype
        self.input = np.random.randn(*input_shape).astype(self.dtype)
        self.global_median = global_median
        self.axis = axis
        self.keep_dims = keep_dims
        self.output_grad_np = np.random.randn(*input_shape).astype(dtype=dtype)

    def forward_mindspore_impl(self):
        net = Median(self.global_median, self.axis, self.keep_dims)
        y, indices = net(Tensor(self.input))
        return y.asnumpy(), indices.asnumpy()
    
    def grad_mindspore_impl(self):
        input_x = Tensor(self.input)
        net = Median(self.global_median, self.axis, self.keep_dims)
        grad_net = Grad(net)
        res = grad_net(input_x)
        return res.asnumpy()
    
    def forward_pytorch_impl(self):
        input_pt = torch.from_numpy(self.input)
        indices = None
        if self.global_median is False:
            y, indices = torch.median(input_pt, axis=self.axis, keepdim= self.keep_dims)
        else:
            y = torch.median(input_pt)
        indices_np = None if indices is None else indices.numpy().astype(np.int64)
        return y.numpy().astype(self.dtype), indices_np
    
    def global_grad_pytorch_impl(self):
        input_pt = torch.from_numpy(self.input)
        input_pt.requires_grad = True
        y = torch.median(input_pt)
        y.backward()
        return input_pt.grad.numpy()

    def grad_pytorch_impl(self):
        input_pt = torch.from_numpy(self.input)
        input_pt.requires_grad = True
        y, indices = torch.median(input_pt, axis=self.axis, keepdim= self.keep_dims)
        y.sum().backward()
        return input_pt.grad.numpy()
    
    def forward_cmp(self):
        y_pytorch, indices_pytorch = self.forward_pytorch_impl()
        y_mindspore, indices_mindspore = self.forward_mindspore_impl()
        assert np.allclose(y_pytorch, y_mindspore)

    def grad_cmp(self):
        grad_ms = self.grad_mindspore_impl()
        if self.global_median is False:
            grad_torch = self.grad_pytorch_impl()
        else:
            grad_torch = self.global_grad_pytorch_impl()
        assert np.allclose(grad_ms, grad_torch)

def median_grad(input_dy, input_x, input_y, indices):
    net = MedianGrad(False, 0, False)
    result = net(Tensor(input_dy), Tensor(input_x), Tensor(input_y), Tensor(indices))
    return result

def global_median_grad(input_dy, input_x, input_y, indices):
    net = MedianGrad(False, 1, False)
    result = net(Tensor(input_dy), Tensor(input_x), Tensor(input_y), Tensor(indices))
    return result


def median(x):
    net = Median(False, 0 ,False)
    result = net(Tensor(x))
    return result

def test_median_grad():
    input_dy = np.array([21, 56, 31]).astype(np.int32)
    input_x = np.array([[1,2,3], [4,5,6], [7,8,9]]).astype(np.int32)
    input_y = np.array([4,5,6]).astype(np.int32)
    indices = np.array([1,1,1]).astype(np.int64)
    expect = median_grad(input_dy, input_x, input_y, indices)
    return expect

def test_global_median_grad():
    input_dy = np.array([21, 56, 31]).astype(np.int32)
    input_x = np.array([[1,2,3], [4,5,6], [7,8,9]]).astype(np.int32)
    input_y = np.array([4,5,6]).astype(np.int32)
    indices = np.array([1,1,1]).astype(np.int64)
    expect = global_median_grad(input_dy, input_x, input_y, indices)
    return expect


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_median_grad_gpu():
    context.set_context(mode=context.GRAPH_MODE, enable_graph_kernel=True, device_target="GPU")
    expect1 = np.array([[0., 0., 0.],[21., 56., 31.],[0., 0., 0.]]).astype(np.float32)
    expect2 = np.array([[0., 21., 0.],[0., 56., 0.],[0., 31., 0.]]).astype(np.float32)
    res1 = test_median_grad().asnumpy()
    res2 = test_global_median_grad().asnumpy()
    assert np.allclose(expect1, res1)
    assert np.allclose(expect2, res2)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu_training
@pytest.mark.env_onecard
def test_median_grad_cpu():
    context.set_context(mode=context.GRAPH_MODE, enable_graph_kernel=True, device_target="CPU")
    expect1 = np.array([[0., 0., 0.],[21., 56., 31.],[0., 0., 0.]]).astype(np.float32)
    expect2 = np.array([[0., 21., 0.],[0., 56., 0.],[0., 31., 0.]]).astype(np.float32)
    res1 = test_median_grad().asnumpy()
    res2 = test_global_median_grad().asnumpy()
    assert np.allclose(expect1, res1)
    assert np.allclose(expect2, res2)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_median_gpu():
    fact = MedianFactory(input_shape=(5,5), global_median=True, axis=0, keep_dims= True)
    fact.forward_cmp()
    fact.grad_cmp()
    fact2 = MedianFactory(input_shape=(5,5), global_median=False, axis=0, keep_dims= True)
    fact2.forward_cmp()
    fact2.grad_cmp()



