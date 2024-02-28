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


class NetWhile(nn.Cell):
    def construct(self, x, y):
        while x < y:
            x = x + x
        return x


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_while(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for while.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor([2.0], ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    y = Tensor([5], ms.float32)
    stub_y = StubTensor(tensor=y)
    stub_y.requires_grad = True
    net = NetWhile()
    output = net(stub_x, stub_y)
    output.backward()
    expect_x_grad = np.array([4.0], dtype=np.float32)
    assert np.allclose(stub_x.grad.asnumpy(), expect_x_grad)
    assert stub_y.grad is None


class NetFor(nn.Cell):
    def construct(self, x, y):
        for i in range(10):
            x = x + y
        return x


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_for(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for for.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    y = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_y = StubTensor(tensor=y)
    stub_y.requires_grad = True
    net = NetFor()
    output = net(stub_x, stub_y)
    output.backward()
    expect_x_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    expect_y_grad = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32)
    assert np.allclose(stub_x.grad.asnumpy(), expect_x_grad)
    assert np.allclose(stub_y.grad.asnumpy(), expect_y_grad)


class NetIf(nn.Cell):
    def __init__(self, step):
        super(NetIf, self).__init__()
        self.step = step
        self.relu = nn.ReLU()
        self.dense = nn.Dense(3, 4)

    def construct(self, x):
        x = self.dense(x)
        if self.step % 2 == 0:
            x = self.relu(x)
        return x


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_if(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for if.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.arange(12).reshape((4, 3)), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    net = NetIf(0)
    output = net(stub_x)
    output.backward()

    y = Tensor(np.arange(12).reshape((4, 3)), ms.float32)
    stub_y = StubTensor(tensor=y)
    stub_y.requires_grad = True
    net = NetIf(1)
    output = net(stub_y)
    output.backward()

    expect_x_grad = np.array([[0.2584, 0.3843, 0.2274],
                              [0.4405, 0.5532, 0.0541],
                              [0.4405, 0.5532, 0.0541],
                              [0.4405, 0.5532, 0.0541]], dtype=np.float32)
    expect_y_grad = np.array([[0.6974, -0.3675, 0.2845],
                              [0.6974, -0.3675, 0.2845],
                              [0.6974, -0.3675, 0.2845],
                              [0.6974, -0.3675, 0.2845]], dtype=np.float32)

    assert np.allclose(stub_x.grad.asnumpy(), expect_x_grad)
    assert np.allclose(stub_y.grad.asnumpy(), expect_y_grad)
