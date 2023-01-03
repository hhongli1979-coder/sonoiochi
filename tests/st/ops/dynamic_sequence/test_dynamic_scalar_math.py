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

context.set_context(mode=context.GRAPH_MODE)


class MathNet(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self):
        return mutable(3) + mutable(4), mutable(4) - mutable(3), mutable(3) * mutable(4), mutable(3) / mutable(4), mutable(3) % mutable(4)


class LogicNet(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self):
        return mutable(3) == mutable(4), mutable(4) > mutable(3), mutable(3) >= mutable(4), mutable(3) < mutable(4), mutable(3) <= mutable(4)


class BitwiseNet(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self):
        return mutable(3) & mutable(4), mutable(4) | mutable(3)


def dyn_math_case():
    expect_add = np.array(7, dtype=np.int64)
    expect_sub = np.array(1, dtype=np.int64)
    expect_mul = np.array(12, dtype=np.int64)
    expect_div = np.array(0.75, dtype=np.float32)
    expect_mod = np.array(3, dtype=np.int64)
    net = MathNet()
    res_add, res_sub, res_mul, res_div, res_mod = net()
    rtol = 1.e-4
    atol = 1.e-4
    assert np.allclose(np.array(res_add), expect_add, rtol, atol, equal_nan=True)
    assert np.allclose(np.array(res_sub), expect_sub, rtol, atol, equal_nan=True)
    assert np.allclose(np.array(res_mul), expect_mul, rtol, atol, equal_nan=True)
    assert np.allclose(np.array(res_div), expect_div, rtol, atol, equal_nan=True)
    assert np.allclose(np.array(res_mod), expect_mod, rtol, atol, equal_nan=True)

def dyn_logic_case():
    net = LogicNet()
    res_eq, res_gt, res_ge, res_lt, res_le = net()
    assert res_eq == False
    assert res_gt == True
    assert res_ge == False
    assert res_lt == True
    assert res_le == True

def dyn_bitwise_case():
    expect_and = np.array(0, dtype=np.int64)
    expect_or = np.array(7, dtype=np.int64)
    net = BitwiseNet()
    res_and, res_or = net()
    rtol = 1.e-4
    atol = 1.e-4
    assert np.allclose(np.array(res_and), expect_and, rtol, atol, equal_nan=True)
    assert np.allclose(np.array(res_or), expect_or, rtol, atol, equal_nan=True)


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
