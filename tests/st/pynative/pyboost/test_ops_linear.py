# Copyright 2023 Huawei Technologies Co., Ltd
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

import mindspore as ms
from mindspore import ops
from mindspore.nn import Cell
from mindspore.ops.auto_generate.gen_pyboost_func import linear

rtol = 1e-3


class LinearCell(Cell):
    def __init__(self):
        super().__init__()
        self.linear = linear

    def construct(self, x, y, bias):
        return self.linear(x, y, bias)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_forward(context_mode):
    """
    Feature: test linear forward
    Description: test linear forward
    Expectation: success
    """
    os.environ["GRAPH_OP_RUN"] = "1"
    ms.context.set_context(mode=context_mode)

    linear_cell = LinearCell()
    #
    # # 2 x 2
    # x = np.array([[1, 2], [3, 4]], np.float32)
    # y = np.array([[5, 6], [7, 8]], np.float32)
    # bias = np.ones_like(x[0])
    #
    # output = linear_cell(ms.tensor(x), ms.tensor(y), ms.tensor(bias)).asnumpy()
    # expect = x @ y.T + bias
    #
    # np.testing.assert_allclose(output, expect, rtol=rtol)

    linear_cell.set_inputs(ms.tensor(shape=[None, None], dtype=ms.float32),
                           ms.tensor(shape=[None, None], dtype=ms.float32),
                           ms.tensor(shape=[None], dtype=ms.float32))

    # 3 x 3
    x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.float32)
    y = np.array([[10, 11, 12], [13, 14, 15], [16, 17, 18]], np.float32)
    bias = np.ones_like(x[0])

    output = linear_cell(ms.tensor(x), ms.tensor(y), ms.tensor(bias)).asnumpy()
    expect = x @ y.T + bias

    np.testing.assert_allclose(output, expect, rtol=rtol)
    del os.environ["GRAPH_OP_RUN"]


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_backward(context_mode):
    """
    Feature: test linear backward
    Description: test linear backward
    Expectation: success
    """
    os.environ["GRAPH_OP_RUN"] = "1"
    ms.context.set_context(mode=context_mode)

    linear_cell = LinearCell()

    # 2 x 2
    x = np.array([[1, 2], [3, 4]], np.float32)
    y = np.array([[5, 6], [7, 8]], np.float32)
    bias = np.ones_like(x[0])

    output = ops.grad(linear_cell, (0))(ms.tensor(x), ms.tensor(y), ms.tensor(bias)).asnumpy()
    expect = np.ones_like(y) @ y

    np.testing.assert_allclose(output, expect, rtol=rtol)

    linear_cell.set_inputs(ms.tensor(shape=[None, None], dtype=ms.float32),
                           ms.tensor(shape=[None, None], dtype=ms.float32),
                           ms.tensor(shape=[None], dtype=ms.float32))

    # 3 x 3
    x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.float32)
    y = np.array([[10, 11, 12], [13, 14, 15], [16, 17, 18]], np.float32)
    bias = np.ones_like(x[0])

    output = ops.grad(linear_cell, (0))(ms.tensor(x), ms.tensor(y), ms.tensor(bias)).asnumpy()
    expect = np.ones_like(y) @ y

    np.testing.assert_allclose(output, expect, rtol=rtol)
    del os.environ["GRAPH_OP_RUN"]
