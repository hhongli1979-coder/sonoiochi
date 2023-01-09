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
from mindspore import context, jit
from mindspore.common import mutable

context.set_context(mode=context.GRAPH_MODE, device_target = "CPU")


class NetSetItem(nn.Cell):
    def __init__(self):
        super().__init__()
        self.seq_slice = seq.SequenceSetItem()

    def construct(self, seq, value, idx):
        return self.seq_slice(seq, value, idx)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_setitem():
    """
    Feature: test sequence_setitem op
    Description: setitem operation on tuple type
    Expectation: the behavior is matched to python style
    """
    seq = mutable((1, 2, 3, 4, 5, 6), True)
    value = 9
    idx = 3
    expect = (1, 2, 3, 9, 5, 6)
    net = NetSetItem()
    res = net(seq, value, idx)
    assert res == expect


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_setitem_dynamic_length_list_constant_index():
    """
    Feature: Setitem operation including variable.
    Description: setitem for dynamic length list and constant index return dynamic length list.
    Expectation: No exception.
    """

    @jit
    def foo():
        a = mutable([1, 2, 3, 4], True)
        a[0] = 20
        return a

    ret = foo()
    expect = [1, 2, 3, 4]
    assert ret == expect
