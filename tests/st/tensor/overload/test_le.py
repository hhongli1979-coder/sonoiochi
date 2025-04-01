# Copyright 2025 Huawei Technologies Co., Ltd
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

class LeNet(nn.Cell):
    def construct(self, x, other):
        return x.le(other)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_le(mode):
    """
    Feature: test Tensor.le.
    Description: Verify the result of Tensor.le.
    Expectation: expect correct forward result.
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net = LeNet()

    # other is tensor
    input_np = np.array([1, 2, 3]).astype(np.int32)
    other_np = np.array([1, 1, 4]).astype(np.int32)
    x = Tensor(input_np, dtype=ms.int32)
    other = Tensor(other_np, dtype=ms.int32)
    expect_output1 = input_np <= other_np
    expect_output2 = np.array([True, False, True])
    output = net(x, other)
    assert np.allclose(output.asnumpy(), expect_output1)
    assert np.allclose(output.asnumpy(), expect_output2)

    # other is scalar
    other = 2.2
    output = net(x, other)
    expect_output3 = np.array([True, True, False])
    assert np.allclose(output.asnumpy(), expect_output3)
