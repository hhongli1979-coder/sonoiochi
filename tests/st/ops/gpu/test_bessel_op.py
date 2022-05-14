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
from mindspore.ops.operations.math_ops import BesselY0, BesselY1
from mindspore.nn import Cell


class BesselY0Net(Cell):
    def __init__(self):
        super().__init__()
        self.bessel_y0 = BesselY0()

    def construct(self, x):
        return self.bessel_y0(x)


class BesselY0GradNet(Cell):
    def __init__(self, network):
        super(BesselY0GradNet, self).__init__()
        self.grad = C.GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, input_data, grad_np):
        gout = self.grad(self.network)(input_data, grad_np)
        return gout


class BesselY1Net(Cell):
    def __init__(self):
        super().__init__()
        self.bessel_y1 = BesselY1()

    def construct(self, x):
        return self.bessel_y1(x)


class BesselY1GradNet(Cell):
    def __init__(self, network):
        super(BesselY1GradNet, self).__init__()
        self.grad = C.GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, input_data, grad_np):
        gout = self.grad(self.network)(input_data, grad_np)
        return gout


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_y0_fp32():
    """
    Feature: BesselY0
    Description: Test float32 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    x_np = np.array([1, 2, 3, 4]).astype(np.float32)
    net = BesselY0Net()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([1, 2, 3, 4]).astype(np.float32)
    grad_net = BesselY0GradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([0.08825696, 0.5103757, 0.3768501, -0.01694074])
    expect_grad_output = np.array([0.06894747, 0.05462675, -0.12235355, 0.00674117])
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_y0_fp16():
    """
    Feature: BesselY0
    Description: Test float16 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    x_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    net = BesselY0Net()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    grad_net = BesselY0GradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([-0.4446, 0.08826, 0.377, 0.3074]).astype(np.float16)
    expect_grad_output = np.array([-0.6543, 0.069, -0.1224, -0.1139]).astype(np.float16)
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_y1_fp32():
    """
    Feature: BesselY1
    Description: Test float32 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    x_np = np.array([1, 2, 3, 4]).astype(np.float32)
    net = BesselY1Net()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([1, 2, 3, 4]).astype(np.float32)
    grad_net = BesselY1GradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([-0.7812128, -0.10703243, 0.32467437, 0.397925735])
    expect_grad_output = np.array([-0.67924094, -0.06035472, 0.08721577, -0.04632737])
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_y1_fp16():
    """
    Feature: BesselY1
    Description: Test float16 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    x_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    net = BesselY1Net()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    grad_net = BesselY1GradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([-1.472, -0.7812, 0.3247, 0.3706]).astype(np.float16)
    expect_grad_output = np.array([-3.676, -0.679, 0.0873, 0.071]).astype(np.float16)
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)
