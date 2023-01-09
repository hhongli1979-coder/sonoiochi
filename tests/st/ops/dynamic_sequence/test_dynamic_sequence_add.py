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
import numpy as np
import pytest

import mindspore.common.dtype as mstype
import mindspore.nn as nn
from mindspore.ops.operations import _sequence_ops as seq
import mindspore.ops as ops
from mindspore import context, jit
from mindspore.common import mutable

context.set_context(mode=context.GRAPH_MODE, device_target = "CPU")


class NetAdd(nn.Cell):
    def __init__(self):
        super().__init__()
        self.seq_add = seq.SequenceAdd()

    def construct(self, x, y):
        return self.seq_add(x, y)


class NetAddOffset(nn.Cell):
    def __init__(self):
        super().__init__()
        self.seq_add_offset = seq.SequenceAddOffset()

    def construct(self, x, y):
        return self.seq_add_offset(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_add():
    """
    Feature: test sequence_add op
    Description: two inputs are dynamic sequence
    Expectation: the result match with tuple result
    """
    x = mutable((1, 2, 3), True)
    y = mutable((4, 5, 6), True)
    # expect = np.array([1, 2, 3, 4, 5, 6], dtype=np.float32)
    expect = (1, 2, 3, 4, 5, 6)
    net = NetAdd()
    res = net(x, y)
    # rtol = 1.e-4
    # atol = 1.e-4
    assert res == expect
    # assert np.allclose(res.asnumpy(), expect, rtol, atol, equal_nan=True)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_add_offset():
    """
    Feature: test sequence_add_offset op
    Description: inputs are dynamic sequence.
    Expectation: the result match with tuple result
    """
    x = mutable((1, 2, 3), True)
    y = mutable((4, 5, 6), True)
    # expect = np.array([1, 2, 3, 4, 5, 6], dtype=np.float32)
    expect = (0, 3)
    net = NetAddOffset()
    res = net(x, y)
    assert res == expect


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_seq_add_list_jit():
    """
    Feature: Dynamic length sequence add operation(list).
    Description: Addition including dynamic length sequence will use SequenceAdd operator
    Expectation: get the correct result.
    """

    @jit
    def seq_add():
        a = mutable([1, 2, 3, 4], True)
        b = mutable([1, 2, 3], True)
        c = a + b
        return c

    res = seq_add()
    expect = [1, 2, 3, 4, 1, 2, 3]
    assert res == expect


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_seq_add_tuple_jit():
    """
    Feature: Dynamic length sequence add operation(tuple).
    Description: Addition including dynamic length sequence will use SequenceAdd operator
    Expectation: get the correct result.
    """

    @jit
    def seq_add():
        a = mutable((1, 2, 3, 4), True)
        b = mutable((1, 2, 3), True)
        c = a + b
        return c

    res = seq_add()
    expect = (1, 2, 3, 4, 1, 2, 3)
    assert res == expect
