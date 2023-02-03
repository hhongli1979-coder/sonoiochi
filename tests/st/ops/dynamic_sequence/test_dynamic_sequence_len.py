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
import pytest

import mindspore.nn as nn
from mindspore.ops.operations import _sequence_ops as seq
from mindspore import context
from mindspore.common import mutable
from mindspore.ops.composite import GradOperation

#context.set_context(mode=context.GRAPH_MODE, device_target = "CPU")
context.set_context(mode=context.GRAPH_MODE, save_graphs=3, save_graphs_path="./dump_ir", device_target = "Ascend")

class Net(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self, x):
        return len(x)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_len_all_dy():
    """
    Feature: test sequence_len op
    Description: two inputs are dynamic sequence
    Expectation: the result match with tuple result
    """
    x = mutable((1, 2, 3, 3, 2, 3), True)
    expect = 6
    net = Net()
    res = net(x)
    assert res == expect


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_len_grad():
    """
    Feature: test sequence_len grad op
    Description: two inputs are dynamic sequence
    Expectation: the result match with tuple result
    """
    x = mutable((1, 2, 3), True)
    dout = mutable(2)
    net = Net()
    grad_func = GradOperation(get_all=True, sens_param=True)(net)
    grad_func(x, dout)
