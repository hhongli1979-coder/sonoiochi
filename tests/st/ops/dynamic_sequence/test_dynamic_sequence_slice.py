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


class NetSlice(nn.Cell):
    def __init__(self):
        super().__init__()
        self.seq_slice = seq.SequenceSlice()

    def construct(self, seq, start, stop, step):
        return self.seq_slice(seq, start, stop, step)


class NetSliceGrad(nn.Cell):
    def __init__(self):
        super().__init__()
        self.seq_slice_grad = seq.SequenceSliceGrad()

    def construct(self, dy, seq, start, stop, step):
        return self.seq_slice_grad(dy, seq, start, stop, step)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_slice_grad():
    """
    Feature: test sequence_slice op
    Description: slice operation on tuple type
    Expectation: the behavior is matched to python style
    """
    seq = mutable((1, 2, 3, 4, 5, 6), True)
    start = 1
    stop = 3
    step = 1
    expect = (2, 3)
    net = NetSlice()
    res = net(seq, start, stop, step)
    assert res == expect


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_slice_grad():
    """
    Feature: test sequence_slice_grad op
    Description: slice_grad operation on tuple type
    Expectation: return a correct result
    """
    dy = (9, 9)
    seq = mutable((1, 2, 3, 4, 5, 6), True)
    start = 1
    stop = 3
    step = 1
    expect = (0, 9, 9, 0, 0, 0)
    net = NetSliceGrad()
    res = net(dy, seq, start, stop, step)
    assert res == expect


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_slice_dynamic_length_sequence_constant_input():
    """
    Feature: Slice operation for dynamic length sequence.
    Description: Slice operation for dynamic length sequence should return dynamic length sequence.
    Expectation: No exception.
    """

    @jit
    def foo():
        a = mutable([1, 2, 3, 4], True)
        ret = a[0:2:1]
        return ret

    ret = foo()
    expect = [1, 2]
    assert ret == expect
