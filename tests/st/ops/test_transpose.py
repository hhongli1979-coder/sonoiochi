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

import os
import numpy as np
import pytest

import mindspore
from mindspore import Tensor, ops, nn, context


class TransposeNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.transpose = ops.Transpose()

    def construct(self, x, perm):
        return self.transpose(x, perm)


def transpose_net(x_shape, perm, dtype, is_dyn=False):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    x = np.random.randn(*x_shape).astype(dtype)

    net = TransposeNet()

    if is_dyn:
        x_dyn = Tensor(shape=[None] * x.ndim, dtype=Tensor(x).dtype)
        net.set_inputs(x_dyn, perm)

    output = net(Tensor(x), perm)
    expected = x.transpose(perm)

    np.testing.assert_allclose(output.asnumpy(), expected, 0, 0)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
def test_transpose(is_dyn=False):
    """
    Feature: test transpose operator in graph mode
    Description: test transpose.
    Expectation: the result is correct
    """
    transpose_net((4, 2, 4096, 128), (0, 3, 2, 1), np.float16, is_dyn)
    transpose_net((111, 222), (1, 0), np.float16, is_dyn)
    transpose_net((111, 222), (1, 0), np.int64, is_dyn)
    transpose_net((3, 4, 2), (0, 2, 1), np.float16, is_dyn)
    transpose_net((2, 2, 2, 32, 2), (0, 1, 2, 4, 3), np.float16, is_dyn)
    transpose_net((2, 2, 2, 2, 32, 2), (0, 1, 2, 3, 5, 4), np.float16, is_dyn)
    print("run transpose success")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
def test_transpose_dyn():
    """
    Feature: test dynamic transpose operator in graph mode
    Description: test transpose.
    Expectation: the result is correct
    """
    test_transpose(True)
