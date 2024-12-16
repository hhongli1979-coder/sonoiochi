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

class DNet(nn.Cell):
    def construct(self, x, axis, index, value):
        return x.index_fill(axis=axis, index=index, value=value)

class Net(nn.Cell):
    def construct(self, input_x, dim, index, value):
        return input_x.index_fill(dim=dim, index=index, value=value)

@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_index_fill(mode):
    """
    Feature: tensor.scatter_add
    Description: Verify the result of scatter_add in pyboost
    Expectation: success
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net = Net()
    input_x = Tensor(np.arange(25).reshape(5, 5), dtype=ms.float32)
    index = Tensor(np.array([0, 1, 1, 2]), dtype=ms.int64)
    value = Tensor(10.0, dtype=ms.float32)
    dim = 0

    outputs = net(input_x, dim, index, value)

    expected_output = np.copy(input_x.asnumpy())
    expected_output[index.asnumpy(), :] = value
    assert np.allclose(outputs.asnumpy(), expected_output)

@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend',
                      'platform_ascend910b'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_index_fill_deprecated(mode):
    """
    Feature: tensor.scatter_add
    Description: Verify the result of scatter_add in pyboost
    Expectation: success
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net = DNet()
    input_x = Tensor(np.arange(25).reshape(5, 5), dtype=ms.float32)
    index = Tensor(np.array([0, 1, 1, 2]), dtype=ms.int32)
    value = Tensor(10.0, dtype=ms.float32)
    dim = 0

    outputs = net(input_x, dim, index, value)

    expected_output = np.copy(input_x.asnumpy())
    expected_output[index.asnumpy(), :] = value
    assert np.allclose(outputs.asnumpy(), expected_output)
