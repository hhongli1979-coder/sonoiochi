# Copyright 2022 Huawei Technologies Co., Ltd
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
from tuple_help import TupleFactory

#context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
context.set_context(mode=context.GRAPH_MODE, save_graphs=3, save_graphs_path="./dump_ir", device_target = "Ascend")

class NetGetItem(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self, seq, idx):
        return seq[idx]


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_getitem():
    """
    Feature: test sequence_getitem op
    Description: setitem operation on tuple type
    Expectation: the behavior is matched to python style
    """
    seq = mutable((1, 2, 3, 4, 5, 6), True)
    idx = 3
    expect = 4
    net = NetGetItem()
    res = net(seq, idx)
    assert res == expect


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_seq_getitem_grad():
    def func(x, y):
        return x[y]

    input_x = (1, 2, 3)
    idx = 1
    net_ms = NetGetItem()
    context.set_context(mode=context.GRAPH_MODE)
    fact = TupleFactory(net_ms, func, (input_x, idx))
    fact.forward_cmp()
    fact.grad_impl()
