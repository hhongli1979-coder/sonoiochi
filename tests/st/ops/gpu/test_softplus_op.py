# Copyright 2020-2022 Huawei Technologies Co., Ltd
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

import mindspore.nn as nn
from mindspore import Tensor
import mindspore.context as context
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.common import dtype as mstype

context.set_context(mode=context.GRAPH_MODE, device_target="GPU")


class SoftplusNet(nn.Cell):
    def __init__(self):
        super(SoftplusNet, self).__init__()
        self.softplus = P.Softplus()

    def construct(self, x):
        return self.softplus(x)


def softplus_compute(x):
    return np.log(1 + np.exp(x))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_softplus_1d():
    x_np = np.random.random((50,)).astype(np.float32)
    y_np = softplus_compute(x_np)

    x_ms = Tensor(x_np)
    net = SoftplusNet()
    y_ms = net(x_ms)

    assert np.allclose(y_np, y_ms.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_softplus_2d():
    x_np = np.random.random((50, 40)).astype(np.float32)
    y_np = softplus_compute(x_np)

    x_ms = Tensor(x_np)
    net = SoftplusNet()
    y_ms = net(x_ms)

    assert np.allclose(y_np, y_ms.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_softplus_4d():
    x_np = np.random.random((32, 3, 224, 224)).astype(np.float32)
    y_np = softplus_compute(x_np)

    x_ms = Tensor(x_np)
    net = SoftplusNet()
    y_ms = net(x_ms)

    assert np.allclose(y_np, y_ms.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_softplus_neg():
    x_np = np.random.random((32, 3, 224, 224)).astype(np.float32) * -1
    y_np = softplus_compute(x_np)

    x_ms = Tensor(x_np)
    net = SoftplusNet()
    y_ms = net(x_ms)

    assert np.allclose(y_np, y_ms.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_softplus_4d_fp16():
    x_np = np.random.random((32, 3, 224, 224)).astype(np.float16)
    y_np = softplus_compute(x_np)

    x_ms = Tensor(x_np)
    net = SoftplusNet()
    y_ms = net(x_ms)

    assert np.allclose(y_np, y_ms.asnumpy(), rtol=5e-3)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_softplus_fp32_overflow():
    """
    Feature: Softplus kernel
    Description: Softplus kernel
    Expectation: The Softplus will not overflow
    """
    x_np = np.array([-95, 5, 200], np.float64)
    y_np = softplus_compute(x_np)

    x_ms = Tensor(x_np, mstype.float32)
    net = SoftplusNet()
    y_ms = net(x_ms)
    assert np.allclose(y_np, y_ms.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_softplus_fp16_overflow():
    """
    Feature: Softplus kernel
    Description: Softplus kernel
    Expectation: The Softplus will not overflow
    """
    x_np = np.array([-200, 0, 100], np.float64)
    y_np = softplus_compute(x_np)

    x_ms = Tensor(x_np, mstype.float16)
    net = SoftplusNet()
    y_ms = net(x_ms)
    assert np.allclose(y_np, y_ms.asnumpy(), 5e-3)


class SoftplusFuncNet(nn.Cell):
    def construct(self, x):
        return F.softplus(x)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_softplus_functional_api_modes(mode):
    """
    Feature: Test softplus functional api.
    Description: Test softplus functional api for Graph and PyNative modes.
    Expectation: The result softplus to the expect value.
    """
    context.set_context(mode=mode, device_target="GPU")
    x = Tensor([1, 2, 3, 4, 5], mstype.float32)
    net = SoftplusFuncNet()
    output = net(x)
    expected = np.array([1.3132615, 2.126928, 3.0485873, 4.01815, 5.0067153], np.float32)
    np.testing.assert_array_almost_equal(output.asnumpy(), expected, decimal=4)
