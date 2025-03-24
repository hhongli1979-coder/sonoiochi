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


class InplaceTanNet(nn.Cell):
    def construct(self, x):
        return x.tan_()


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


@arg_mark(plat_marks=['platform_ascend910b', 'platform_ascend'],
          level_mark='level0', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tan(mode):
    """
    Feature: test Tensor.tan_
    Description: Verify the result of Tensor.tan_
    Expectation: expect correct forward result
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    x = Tensor(np.array([-1.0, 0.0, 1.0]), ms.float32)
    net = InplaceTanNet()
    ms_output = net(x)
    expect_output = np.array([-1.5574077, 0., 1.5574077])
    atol = 1e-4
    assert np.allclose(ms_output.asnumpy(), expect_output, atol=atol)
