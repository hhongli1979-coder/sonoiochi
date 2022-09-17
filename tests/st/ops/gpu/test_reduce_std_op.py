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

import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import composite as C
from mindspore.ops.operations.math_ops import ReduceStd
from mindspore.nn import Cell
context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")


class ReduceStdNet(Cell):
    def __init__(self, axis, unbiased, keep_dims):
        super().__init__()
        self.reduce_std = ReduceStd(axis=axis, unbiased=unbiased, keep_dims=keep_dims)

    def construct(self, x):
        return self.reduce_std(x)


class ReduceStdGradNet(Cell):
    def __init__(self, network):
        super(ReduceStdGradNet, self).__init__()
        self.grad = C.GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, input_data, grad_np):
        gout = self.grad(self.network)(input_data, grad_np)
        return gout


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_reducestd_2x2_float16():
    """
    Feature: ReduceStd
    Description: Test float16 of input
    Expectation: The results are as expected
    """
    x_np = np.array([[4, 8], [1, 9]]).astype(np.float16)
    axis = [0]
    unbiased = True
    keep_dims = False
    net = ReduceStdNet(axis, unbiased, keep_dims)
    output_ms = net(Tensor(x_np))
    output_ms_std = output_ms[0].asnumpy()
    output_ms_mean = output_ms[1].asnumpy()
    grad_np_std = np.array([2, 3]).astype(np.float16)
    grad_np_mean = np.array([2, 3]).astype(np.float16)
    grad_net = ReduceStdGradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), (Tensor(grad_np_std), Tensor(grad_np_mean)))[0]
    expect_output_std = np.array([2.121, 0.707]).astype(np.float16)
    expect_output_mean = np.array([2.5, 8.5]).astype(np.float16)
    expect_output_grad = np.array([[2.414, -0.621], [-0.414, 3.621]]).astype(np.float16)
    assert np.allclose(output_ms_std, expect_output_std)
    assert np.allclose(output_ms_mean, expect_output_mean)
    assert np.allclose(output_grad_ms.asnumpy(), expect_output_grad)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_reducestd_1x2x3_float32():
    """
    Feature: ReduceStd
    Description: Test float32 of input
    Expectation: The results are as expected
    """
    x_np = np.array([[[1, 2, 3], [4, 5, 6]]]).astype(np.float32)
    axis = [0, 1]
    unbiased = False
    keep_dims = True
    net = ReduceStdNet(axis, unbiased, keep_dims)
    output_ms = net(Tensor(x_np))
    output_ms_std = output_ms[0].asnumpy()
    output_ms_mean = output_ms[1].asnumpy()
    grad_np_std = np.array([[[1, 2, 3]]]).astype(np.float32)
    grad_np_mean = np.array([[[1, 2, 3]]]).astype(np.float32)
    grad_net = ReduceStdGradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), (Tensor(grad_np_std), Tensor(grad_np_mean)))[0]
    expect_output_mean = np.array([[[2.5, 3.5, 4.5]]]).astype(np.float32)
    expect_output_std = np.array([[[1.5, 1.5, 1.5]]]).astype(np.float32)
    expect_output_grad = np.array([[[0, 0, 0], [1, 2, 3]]]).astype(np.float32)
    assert np.allclose(output_ms_std, expect_output_std)
    assert np.allclose(output_ms_mean, expect_output_mean)
    assert np.allclose(output_grad_ms.asnumpy(), expect_output_grad)
