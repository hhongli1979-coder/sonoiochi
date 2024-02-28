# Copyright 2024 Huawei Technologies Co., Ltd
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
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindspore._c_expression import jit_mode_pi_enable
from mindspore.common._stub_tensor import StubTensor

jit_mode_pi_enable()


class Net(nn.Cell):
    def construct(self, x):
        return x


@pytest.mark.skip
@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_x(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for return x.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.random.rand(3, 4), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    net = Net()
    output = net(stub_x)
    output.backward()
    expect_grad = np.ones((3, 4))
    assert np.allclose(stub_x.grad.asnumpy(), expect_grad)


class NetScalar(nn.Cell):
    def construct(self, x):
        return x * 2.0


@pytest.mark.skip
@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_with_scalar(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for x * scalar.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.random.rand(3, 4), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    net = Net()
    output = net(stub_x)
    output.backward()
    expect_grad = 2.0 * np.ones((3, 4))
    assert np.allclose(stub_x.grad.asnumpy(), expect_grad)


class NetAdd(nn.Cell):
    def construct(self, x, y):
        return x + y


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_add(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for x + y.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    y = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_y = StubTensor(tensor=y)
    stub_y.requires_grad = True
    net = NetAdd()
    output = net(stub_x, stub_y)
    output.backward()
    expect_x_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    expect_y_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    assert np.allclose(stub_x.grad.asnumpy(), expect_x_grad)
    assert np.allclose(stub_y.grad.asnumpy(), expect_y_grad)


class NetSub(nn.Cell):
    def construct(self, x, y):
        return x - y


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_sub(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for x - y.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    y = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_y = StubTensor(tensor=y)
    stub_y.requires_grad = True
    net = NetSub()
    output = net(stub_x, stub_y)
    output.backward()
    expect_x_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    expect_y_grad = np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32)
    assert np.allclose(stub_x.grad.asnumpy(), expect_x_grad)
    assert np.allclose(stub_y.grad.asnumpy(), expect_y_grad)


class NetMul(nn.Cell):
    def construct(self, x, y):
        return x * y


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_mul(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for x * y.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    y = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_y = StubTensor(tensor=y)
    stub_y.requires_grad = True
    net = NetMul()
    output = net(stub_x, stub_y)
    output.backward()
    expect_x_grad = np.array([0.7400, 0.0400, 0.3000, 0.5600], dtype=np.float32)
    expect_y_grad = np.array([0.7400, 0.0400, 0.3000, 0.5600], dtype=np.float32)
    assert np.allclose(stub_x.grad.asnumpy(), expect_x_grad)
    assert np.allclose(stub_y.grad.asnumpy(), expect_y_grad)


class NetDiv(nn.Cell):
    def construct(self, x, y):
        return x / y


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_div(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for x / y.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([0.75, 0.04, 0.30, 0.56]), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    y = Tensor(np.array([1.25, 0.04, 0.4, 0.8]), ms.float32)
    stub_y = StubTensor(tensor=y)
    stub_y.requires_grad = True
    net = NetDiv()
    output = net(stub_x, stub_y)
    output.backward()
    expect_x_grad = np.array([0.8000, 25.0000, 2.5000, 1.2500], dtype=np.float32)
    expect_y_grad = np.array([-0.4800, -25.0000, -1.8750, -0.8750], dtype=np.float32)
    assert np.allclose(stub_x.grad.asnumpy(), expect_x_grad)
    assert np.allclose(stub_y.grad.asnumpy(), expect_y_grad)
