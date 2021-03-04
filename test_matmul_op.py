# Copyright 2020 Huawei Technologies Co., Ltd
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
from mindspore.common import dtype as mstype
from mindspore.ops import operations as P


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
class MatMulNet(nn.Cell):
    def __init__(self, transpose_a=False, transpose_b=False):
        super(MatMulNet, self).__init__()
        self.matmul = P.MatMul(transpose_a, transpose_b)

    def construct(self, x, y):
        return self.matmul(x, y)

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_4d_transpose_a():
    input_x = Tensor(np.arange(4000*4000).reshape(4000, 4000), mstype.float32)
    input_y = Tensor(np.arange(4000*4000).reshape(4000, 4000), mstype.float32)

    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')
    net = MatMulNet(transpose_a = True)
    output = net(input_x, input_y)
    print(output)
    # expect = [[[[20, 23, 26, 29]],
    #            [[200, 212, 224, 236]],
    #            [[596, 617, 638, 659]],
    #            [[1208, 1238, 1268, 1298]]],

    #           [[[2036, 2075, 2114, 2153]],
    #            [[3080, 3128, 3176, 3224]],
    #            [[4340, 4397, 4454, 4511]],
    #            [[5816, 5882, 5948, 6014]]]]
    # assert (output.asnumpy() == expect).all()
