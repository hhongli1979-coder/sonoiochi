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
    def __init__(self):
        super(Net, self).__init__()
        self.dense = nn.Dense(3, 4)
        self.relu = nn.ReLU()

    def construct(self, x):
        x = self.dense(x)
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
def test_intermediate_value(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for intermediate value.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    net = Net()
    output = net(stub_x)
    output_hat = output + output
    output_hat.backward()
    assert output.grad is None
    assert output_hat.grad is None
    expect_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    assert np.allclose(stub_x.grad.asnumpy(), expect_grad)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_multi_loss(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for multiple loss.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    y = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_y = StubTensor(tensor=y)
    stub_y.requires_grad = True
    net = Net()
    output = net(stub_x)
    output.backward()
    output1 = output + y
    output1.backward()
    expect_x_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    expect_y_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    assert np.allclose(stub_x.grad.asnumpy(), expect_x_grad)
    assert np.allclose(stub_y.grad.asnumpy(), expect_y_grad)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_joint_loss(mode):
    """
    Feature: Autograd.
    Description: Verify the result of autograd for joint loss.
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_x = StubTensor(tensor=x)
    stub_x.requires_grad = True
    y = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_y = StubTensor(tensor=y)
    stub_y.requires_grad = True
    y1 = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), ms.float32)
    stub_y1 = StubTensor(tensor=y1)
    stub_y1.requires_grad = True
    net = Net()
    output = net(stub_x)
    output1 = output + y1
    output2 = output + y1
    (output1 + output2).backward()
    expect_x_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    expect_y_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    expect_y1_grad = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    assert np.allclose(stub_x.grad.asnumpy(), expect_x_grad)
    assert np.allclose(stub_y.grad.asnumpy(), expect_y_grad)
    assert np.allclose(stub_y1.grad.asnumpy(), expect_y1_grad)
