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
from mindspore.ops.operations.math_ops import BesselI0, BesselI0e, BesselI1, BesselI1e
from mindspore.nn import Cell


class BesselI0Net(Cell):
    def __init__(self):
        super().__init__()
        self.bessel_i0 = BesselI0()

    def construct(self, x):
        return self.bessel_i0(x)


class BesselI0GradNet(Cell):
    def __init__(self, network):
        super(BesselI0GradNet, self).__init__()
        self.grad = C.GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, input_data, grad_np):
        gout = self.grad(self.network)(input_data, grad_np)
        return gout


class BesselI0eNet(Cell):
    def __init__(self):
        super().__init__()
        self.bessel_i0e = BesselI0e()

    def construct(self, x):
        return self.bessel_i0e(x)


class BesselI0eGradNet(Cell):
    def __init__(self, network):
        super(BesselI0eGradNet, self).__init__()
        self.grad = C.GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, input_data, grad_np):
        gout = self.grad(self.network)(input_data, grad_np)
        return gout


class BesselI1Net(Cell):
    def __init__(self):
        super().__init__()
        self.bessel_i1 = BesselI1()

    def construct(self, x):
        return self.bessel_i1(x)


class BesselI1GradNet(Cell):
    def __init__(self, network):
        super(BesselI1GradNet, self).__init__()
        self.grad = C.GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, input_data, grad_np):
        gout = self.grad(self.network)(input_data, grad_np)
        return gout


class BesselI1eNet(Cell):
    def __init__(self):
        super().__init__()
        self.bessel_i1e = BesselI1e()

    def construct(self, x):
        return self.bessel_i1e(x)


class BesselI1eGradNet(Cell):
    def __init__(self, network):
        super(BesselI1eGradNet, self).__init__()
        self.grad = C.GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, input_data, grad_np):
        gout = self.grad(self.network)(input_data, grad_np)
        return gout


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_i0_fp32():
    """
    Feature: BesselI0
    Description: Test float32 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    x_np = np.array([1, 2, 3, 4]).astype(np.float32)
    net = BesselI0Net()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([1, 2, 3, 4]).astype(np.float32)
    grad_net = BesselI0GradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([1.26606584e+00, 2.27958536e+00, 4.88079262e+00, 1.13019218e+01])
    expect_grad_output = np.array([5.65159082e-01, 3.18127370e+00, 1.18601112e+01, 3.90378609e+01])
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_i0_fp16():
    """
    Feature: BesselI0
    Description: Test float16 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    x_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    net = BesselI0Net()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    grad_net = BesselI0GradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([1.0635e+00, 1.2656e+00, 4.8789e+00, 5.7422e+00]).astype(np.float16)
    expect_grad_output = np.array([1.2891e-01, 5.6494e-01, 1.1859e+01, 1.5133e+01]).astype(np.float16)
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_i0e_fp32():
    """
    Feature: BesselI0e
    Description: Test float32 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    x_np = np.array([1, 2, 3, 4]).astype(np.float32)
    net = BesselI0eNet()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([1, 2, 3, 4]).astype(np.float32)
    grad_net = BesselI0eGradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([4.65759605e-01, 3.08508337e-01, 2.43000358e-01, 2.07001925e-01])
    expect_grad_output = np.array([-2.57849187e-01, -1.86478108e-01, -1.38520941e-01, -1.13004327e-01])
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_i0e_fp16():
    """
    Feature: BesselI0e
    Description: Test float16 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    x_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    net = BesselI0eNet()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    grad_net = BesselI0eGradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([6.4502e-01, 4.6582e-01, 2.4304e-01, 2.3425e-01]).astype(np.float16)
    expect_grad_output = np.array([-2.4438e-01, -2.5781e-01, -1.3879e-01, -1.3196e-01]).astype(np.float16)
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_i1_fp32():
    """
    Feature: BesselI1
    Description: Test float32 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    x_np = np.array([1, 2, 3, 4]).astype(np.float32)
    net = BesselI1Net()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([1, 2, 3, 4]).astype(np.float32)
    grad_net = BesselI1GradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([5.65159082e-01, 1.59063685e+00, 3.95337033e+00, 9.75946522e+00])
    expect_grad_output = np.array([7.00906754e-01, 2.96853399e+00, 1.06890078e+01, 3.54482231e+01])
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_i1_fp16():
    """
    Feature: BesselI1
    Description: Test float16 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    x_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    net = BesselI1Net()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    grad_net = BesselI1GradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([2.5781e-01, 5.6494e-01, 3.9531e+00, 4.7305e+00]).astype(np.float16)
    expect_grad_output = np.array([2.7393e-01, 7.0068e-01, 1.0688e+01, 1.3648e+01]).astype(np.float16)
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_i1e_fp32():
    """
    Feature: BesselI1e
    Description: Test float32 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    x_np = np.array([1, 2, 3, 4]).astype(np.float32)
    net = BesselI1eNet()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([1, 2, 3, 4]).astype(np.float32)
    grad_net = BesselI1eGradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([0.20791042, 0.21526928, 0.19682671, 0.17875084])
    expect_grad_output = np.array([0.04993877, -0.02879119, -0.05830577, -0.06574655])
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bessel_i1e_fp16():
    """
    Feature: BesselI1e
    Description: Test float16 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    x_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    net = BesselI1eNet()
    output_ms = net(Tensor(x_np))
    grad_np = np.array([0.5, 1, 3, 3.2]).astype(np.float16)
    grad_net = BesselI1eGradNet(net)
    output_grad_ms = grad_net(Tensor(x_np), Tensor(grad_np))
    expect_output = np.array([0.1564, 0.2079, 0.1968, 0.193]).astype(np.float16)
    expect_grad_output = np.array([0.0879 ,  0.05005, -0.0575 , -0.0613]).astype(np.float16)
    assert np.allclose(output_ms.asnumpy(), expect_output)
    assert np.allclose(output_grad_ms[0].asnumpy(), expect_grad_output)