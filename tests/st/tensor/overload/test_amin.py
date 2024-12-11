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
import pytest
import numpy as np
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from tests.mark_utils import arg_mark


class Net(nn.Cell):
    def construct(self, x, dim=(), keepdim=False):
        return x.amin(dim, keepdim)


class Net1(nn.Cell):
    def construct(self, x, dim=(), keepdim=False):
        return x.amin(dim=dim, keepdim=keepdim)


class Net2(nn.Cell):
    def construct(self, x, dim=(), keepdim=False):
        return x.amin(keepdim=keepdim, dim=dim)


class Net3(nn.Cell):
    def construct(self, x, axis=None, keepdims=False):
        return x.amin(axis, keepdims=keepdims)


class Net4(nn.Cell):
    def construct(self, x, axis=None, keepdims=False, *, initial=None, where=None):
        return x.amin(axis, keepdims, initial=initial, where=where)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_amin_pyboost(mode):
    """
    Feature: Tensor.amin.
    Description: Verify the result of amin in pyboost.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net = Net()
    net1 = Net1()
    net2 = Net2()
    input_x = Tensor(np.array([[1, 2, 3, 4], [4, 5, 6, 7]]), ms.float32)
    dim = 0
    keepdim = True
    expect_out = np.array([[1., 2., 3., 4.]])
    assert np.allclose(net(input_x, dim, keepdim).asnumpy(), expect_out)
    assert np.allclose(net1(input_x, dim, keepdim).asnumpy(), expect_out)
    assert np.allclose(net2(input_x, dim, keepdim).asnumpy(), expect_out)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_amin_python(mode):
    """
    Feature: Tensor.amin
    Description: Verify the result of amin in python.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net3 = Net3()
    net4 = Net4()
    input_x = Tensor(np.array([[1, 2, 3, 4], [4, 5, 6, 7]]), ms.float32)
    axis = 0
    keepdims = True
    expect_ouput1 = np.array([[1., 2., 3., 4.]])
    assert np.allclose(net3(input_x, axis, keepdims).asnumpy(), expect_ouput1)
    assert np.allclose(net4(input_x, axis, keepdims).asnumpy(), expect_ouput1)
