# Copyright 2021 Huawei Technologies Co., Ltd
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

from tkinter.tix import Tree
import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


class Netnan(nn.Cell):
    def __init__(self):
        super(Netnan, self).__init__()
        self.isnan = P.IsNan()

    def construct(self, x):
        return self.isnan(x)


x1 = np.array([[1.2, 2, np.nan, 88]]).astype(np.half)
x2 = np.array([[1.2, 2, np.nan, 88]]).astype(np.float)
x3 = np.array([[1.2, 2, np.nan, 88]]).astype(np.float16)
x4 = np.array([[1.2, 2, np.nan, 88]]).astype(np.float32)
x5 = np.array([[1.2, 2, np.nan, 88]]).astype(np.float64)
x6 = np.array([[1.2, 2, np.nan, 88]]).astype(np.double)
x7 = np.array([[np.inf, 1, 88.0, 0]]).astype(np.float32)
x8 = np.array([[1, 2], [3, 4], [5.0, np.nan]]).astype(np.float32)

result1 = [[False, False, True, False]]

result2 = [[False, False, False, False]]

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_nan():
    ms_isnan = Netnan()
    output1 = ms_isnan(Tensor(x1))
    assert (output1.asnumpy() == result1).all()

    output2 = ms_isnan(Tensor(x2))
    assert (output2.asnumpy() == result1).all()

    output3 = ms_isnan(Tensor(x3))
    assert (output3.asnumpy() == result1).all()

    output4 = ms_isnan(Tensor(x4))
    assert (output4.asnumpy() == result1).all()

    output5 = ms_isnan(Tensor(x5))
    assert (output5.asnumpy() == result1).all()

    output6 = ms_isnan(Tensor(x6))
    assert (output6.asnumpy() == result1).all()

    output7 = ms_isnan(Tensor(x7))
    assert (output7.asnumpy() == result2).all()

    output8 = ms_isnan(Tensor(x8))
    expect1 = [[False, False], [False, False], [False, True]]
    assert (output8.asnumpy() == expect1).all()
