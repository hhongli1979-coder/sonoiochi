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
from mindspore import Tensor, mint
from mindspore.common.api import _pynative_executor

class MinNet(nn.Cell):
    def construct(self, x):
        return mint.min(x)


class MinDimNet(nn.Cell):
    def construct(self, x, axis=0, keep_dims=False):
        return mint.min(x, axis, keep_dims)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_min(mode):
    """
    Feature: test mint.min
    Description: Verify the result of mint.min
    Expectation: expect correct forward result
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net = MinNet()
    net1 = MinDimNet()

    x = Tensor(np.array([[1., 25., 5., 7.], [4., 11., 6., 21.]]), ms.float32)
    output = net(x)
    expect_output = 1.0
    assert np.allclose(output.asnumpy(), expect_output)
    output1 = net1(x, axis=-1, keep_dims=True)
    expect_output1_0 = np.array([[0], [0]], dtype=np.float32)
    expect_output1_1 = np.array([[1.], [4.]], dtype=np.float32)
    assert np.allclose(output1[0].asnumpy(), expect_output1_0)
    assert np.allclose(output1[1].asnumpy(), expect_output1_1)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_min_with_input_type_error(mode):
    """
    Feature: test mint.min
    Description: Verify the result of mint.min with input type error
    Expectation: expect correct forward result
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net = MinNet()
    net1 = MinDimNet()

    x_np = np.array([[1., 25., 5., 7.], [4., 11., 6., 21.]]).astype(np.float32)
    x = Tensor(x_np, ms.float32)
    with pytest.raises(TypeError) as error_info:
        net(x_np)
        _pynative_executor.sync()
    assert "Failed calling min with " in str(error_info.value)

    with pytest.raises(TypeError) as error_info:
        net1(x_np, axis=-1, keep_dims=True)
        _pynative_executor.sync()
    assert "Failed calling min with " in str(error_info.value)

    with pytest.raises(TypeError) as error_info:
        net1(x, axis=None, keep_dims=True)
        _pynative_executor.sync()
    assert "Failed calling min with " in str(error_info.value)

    with pytest.raises(TypeError) as error_info:
        net1(x_np, axis=None, keep_dims=False)
        _pynative_executor.sync()
    assert "Failed calling min with " in str(error_info.value)

    with pytest.raises(TypeError) as error_info:
        net1(x_np, axis=-1, keep_dims=-1)
        _pynative_executor.sync()
    assert "Failed calling min with " in str(error_info.value)
