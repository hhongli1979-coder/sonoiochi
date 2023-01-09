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
from mindspore.ops.operations import _scalar_ops
import mindspore.ops as ops
from mindspore import context
from mindspore.common import mutable

context.set_context(mode=context.GRAPH_MODE, device_target = "CPU")


class MathNet(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self, x, y):
        return x + y, x - y, x *y, x / y, x % y


class LogicNet(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self, x, y):
        return x == y, x > y, x >= y, x < y, x <= y


class BitwiseNet(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self, x, y):
        return x & y, x | y


def dyn_math_case():
    expect_add = 7
    expect_sub = -1
    expect_mul = 12
    expect_div = 0.75
    expect_mod = 3
    x = mutable(3)
    y = mutable(4)
    net = MathNet()
    res_add, res_sub, res_mul, res_div, res_mod = net(x, y)
    assert res_add == expect_add
    assert res_sub == expect_sub
    assert res_mul == expect_mul
    assert res_div == expect_div
    assert res_mod == expect_mod

def dyn_logic_case():
    net = LogicNet()
    x = mutable(3)
    y = mutable(4)
    res_eq, res_gt, res_ge, res_lt, res_le = net(x, y)
    assert res_eq == False
    assert res_gt == False
    assert res_ge == False
    assert res_lt == True
    assert res_le == True

def dyn_bitwise_case():
    expect_and = 0
    expect_or = 7
    net = BitwiseNet()
    x = mutable(3)
    y = mutable(4)
    res_and, res_or = net(x, y)
    assert expect_and == res_and
    assert expect_or == res_or


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_to_tensor():
    """
    Feature: test xxToTensor.
    Description: inputs is dynamic sequence or scalar.
    Expectation: the result match with numpy result
    """
    dyn_math_case()
    dyn_logic_case()
