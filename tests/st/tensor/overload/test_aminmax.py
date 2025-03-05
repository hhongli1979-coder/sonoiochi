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
from tests.mark_utils import arg_mark

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor


class Net1(nn.Cell):
    def construct(self, x, dim):
        output = x.aminmax(dim=dim)
        return output


class Net2(nn.Cell):
    def construct(self, x, keepdim):
        output = x.aminmax(keepdim=keepdim)
        return output


class Net3(nn.Cell):
    def construct(self, x, dim, keepdim):
        output = x.aminmax(dim=dim, keepdim=keepdim)
        return output


@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_aminmax_pyboost(mode):
    """
    Feature: tensor.aminmax
    Description: Verify the result of aminmax in pyboost
    Expectation: success
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    x = Tensor(np.array([0.0, 0.4, 0.6, 0.7, 0.1]), ms.float32)
    net = Net1()
    output_min, output_max = net(x, None)
    expect_min = Tensor(np.array(0.0), ms.float32)
    expect_max = Tensor(np.array(0.7), ms.float32)
    assert np.allclose(output_min.asnumpy(), expect_min.asnumpy())
    assert np.allclose(output_max.asnumpy(), expect_max.asnumpy())

    x = Tensor(np.array([[0.0, 0.4, 0.6, 0.7, 0.1], [0.78, 0.97, 0.5, 0.82, 0.99]]), ms.float32)
    net = Net2()
    output_min, output_max = net(x, True)
    expect_min = Tensor(np.array([[0.0]]), ms.float32)
    expect_max = Tensor(np.array([[0.99]]), ms.float32)
    assert np.allclose(output_min.asnumpy(), expect_min.asnumpy())
    assert np.allclose(output_max.asnumpy(), expect_max.asnumpy())

    x = Tensor(np.array([[0.0, 0.4, 0.6, 0.7, 0.1], [0.78, 0.97, 0.5, 0.82, 0.99]]), ms.float32)
    net = Net3()
    output_min, output_max = net(x, 0, False)
    expect_min_shape = (5,)
    expect_max_shape = (5,)
    assert np.allclose(output_min.shape, expect_min_shape)
    assert np.allclose(output_min.shape, expect_max_shape)


class Net4(nn.Cell):
    def construct(self, x):
        output = x.aminmax()
        return output


class Net5(nn.Cell):
    def construct(self, x, axis):
        output = x.aminmax(axis=axis)
        return output


class Net6(nn.Cell):
    def construct(self, x, keepdims):
        output = x.aminmax(keepdims=keepdims)
        return output


class Net7(nn.Cell):
    def construct(self, x, axis, keepdims):
        output = x.aminmax(axis=axis, keepdims=keepdims)
        return output


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend',
                      'platform_ascend910b'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_aminmax_python(mode):
    """
    Feature: ops.aminmax
    Description: Verify the result of aminmax in python
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([0.0, 0.4, 0.6, 0.7, 0.1]), ms.float32)
    net = Net4()
    output_min, output_max = net(x)
    expect_min = Tensor(np.array(0.0), ms.float32)
    expect_max = Tensor(np.array(0.7), ms.float32)
    assert np.allclose(output_min.asnumpy(), expect_min.asnumpy())
    assert np.allclose(output_max.asnumpy(), expect_max.asnumpy())

    net = Net5()
    output_min, output_max = net(x, 0)
    expect_min = Tensor(np.array(0.0), ms.float32)
    expect_max = Tensor(np.array(0.7), ms.float32)
    assert np.allclose(output_min.asnumpy(), expect_min.asnumpy())
    assert np.allclose(output_max.asnumpy(), expect_max.asnumpy())

    net = Net6()
    output_min, output_max = net(x, True)
    expect_min = Tensor(np.array([0.0]), ms.float32)
    expect_max = Tensor(np.array([0.7]), ms.float32)
    assert np.allclose(output_min.asnumpy(), expect_min.asnumpy())
    assert np.allclose(output_max.asnumpy(), expect_max.asnumpy())

    x = Tensor(np.array(32), ms.float32)
    net = Net7()
    output_min, output_max = net(x, 0, True)
    expect_min_shape = (1,)
    expect_max_shape = (1,)
    assert np.allclose(output_min.shape, expect_min_shape)
    assert np.allclose(output_min.shape, expect_max_shape)
