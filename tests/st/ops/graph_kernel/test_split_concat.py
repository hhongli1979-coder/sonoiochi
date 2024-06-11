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
import mindspore.ops as ops
import mindspore.context as context
from mindspore import Tensor
from mindspore.nn import Cell
from tests.st.ops.graph_kernel.gk_utils import AssertGKEnable


class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.split = ops.Split(0, 2)
        self.concat = ops.Concat(1)

    def construct(self, x0):
        y0 = self.split(x0)
        y1 = self.concat(y0)
        return y1


def get_output(x0, enable_graph_kernel):
    if enable_graph_kernel:
        context.set_context(jit_config={"jit_level": "O1"})
    else:
        context.set_context(jit_config={"jit_level": "O0"})
    context.set_context(enable_graph_kernel=enable_graph_kernel)
    with AssertGKEnable(enable_graph_kernel):
        net = Net()
        out = net(x0)
    return out


def run_test(shape):
    x0 = np.random.normal(0, 1, shape).astype(np.float16)
    x0_ms = Tensor(x0, mindspore.bfloat16)
    expect = get_output(x0_ms, False)
    output = get_output(x0_ms, True)
    assert np.allclose(expect.asnumpy(), output.asnumpy(), 1e-3, 1e-3)


@pytest.mark.level1
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_split_concat_simplify():
    """
    Feature: test split concat simplify
    Description: simplify split+concat to reshape
    Expectation: the result match with the expected result
    """
    context.set_context(mode=context.GRAPH_MODE)
    np.random.seed(1)
    run_test((2, 4, 8))  # can simplify
    run_test((4, 4, 8))  # can not simplify
