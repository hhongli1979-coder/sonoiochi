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

import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


class Netinf(nn.Cell):
    def __init__(self):
        super(Netinf, self).__init__()
        self.isinf = P.IsInf()

    def construct(self, x):
        return self.isinf(x)


x1 = np.array([[5.0, np.inf, 6.8, np.inf]]).astype(np.float)
x2 = np.array([[5.0, np.inf, 6.8, np.inf]]).astype(np.half)
x3 = np.array([[5.0, np.inf, 6.8, np.inf]]).astype(np.float16)
x4 = np.array([[5.0, np.inf, 6.8, np.inf]]).astype(np.float32)
x5 = np.array([[5.0, np.inf, 6.8, np.inf]]).astype(np.double)
x6 = np.array([["5.0", np.inf, "6.8", np.inf]])
x7 = np.array([[1, 2], [3, 4], [5.0, 88.0]]).astype(np.int)
x8 = np.array([[1, 2], [3, 4], [5.0, 88.0]]).astype(np.double)
x9 = np.array([[5.0, np.inf, 6.8, np.inf]]).astype(np.float64)

result = np.array([[False, True, False, True]])

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_inf():
    ms_isinf = Netinf()
    output1 = ms_isinf(Tensor(x1))
    assert (output1.asnumpy() == result).all()

    output2 = ms_isinf(Tensor(x2))
    assert (output2.asnumpy() == result).all()

    output3 = ms_isinf(Tensor(x3))
    assert (output3.asnumpy() == result).all()
    
    output4 = ms_isinf(Tensor(x4))
    assert (output4.asnumpy() == result).all()

    output5 = ms_isinf(Tensor(x5))
    assert (output5.asnumpy() == result).all()
    
    output6 = ms_isinf(Tensor(x6))
    assert (output6.asnumpy() == result).all()

    output9 = ms_isinf(Tensor(x9))
    assert (output9.asnumpy() == result).all()

    output7 = ms_isinf(Tensor(x7))
    expect1 = [[False, False], [False, False], [False, False]]
    assert (output7.asnumpy() == expect1).all()

    output8 = ms_isinf(Tensor(x8))
    expect2 = [[False, False], [False, False], [False, False]]
    assert (output8.asnumpy() == expect2).all()
