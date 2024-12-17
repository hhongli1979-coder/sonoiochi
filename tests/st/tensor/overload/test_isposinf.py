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
"""Test the overload functional method"""
from tests.mark_utils import arg_mark
import mindspore as ms
import mindspore.nn as nn
import numpy as np
import pytest

from mindspore.common import dtype as mstype


class Net(nn.Cell):
    def construct(self, x):
        return x.isposinf()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_method_isposinf(mode):
    """
    Feature: Functional.
    Description: Test functional feature with Tensor.isposinf.
    Expectation: Run success
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net = Net()
    input_np = np.random.randn(2, 3).astype(np.float32)
    input_np[0][2] = float('inf')
    input_np[1][1] = -float('inf')
    input_x = ms.Tensor(input_np, mstype.float32)
    output = net(input_x).asnumpy()
    expect = np.isposinf(input_np)
    assert np.array_equal(output, expect)
