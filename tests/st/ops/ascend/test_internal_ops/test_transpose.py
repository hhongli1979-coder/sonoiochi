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
import mindspore
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor

class TransposeNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.transpose = ops.Transpose()

    def construct(self, x, perm):
        return self.transpose(x, perm)


def transpose_net(x_shape, perm, dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

    x = np.random.randn(*x_shape).astype(dtype)

    net = TransposeNet()
    output = net(Tensor(x), perm)
    expected = x.transpose(perm)

    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


def test_transpose():
    """
    Feature: test transpose operator in graph mode
    Description: test transpose.
    Expectation: the result is correct
    """
    x_shape = (4, 2, 4096, 128)
    perm = (0,3,2,1)
    dtype=np.float16
    transpose_net(x_shape, perm, dtype)


