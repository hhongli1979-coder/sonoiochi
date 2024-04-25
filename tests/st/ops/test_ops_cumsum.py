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
import pytest
import numpy as np
import mindspore
from mindspore import Tensor
import mindspore.common.dtype as mstype
import mindspore.ops as ops

def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

def generate_expect_forward_output(x, axis, dtype=None):
    if dtype is not None:
        return np.cumsum(x, axis, dtype)
    else:
        return np.cumsum(x, axis)

def generate_expect_backward_output(input_tensor, axis, dtype):
    output = np.cumsum(np.ones_like(input_tensor))
    return np.flip(output, axis).astype(dtype)


class CumSum(mindspore.nn.Cell):
    def __init__(self, axis, dtype):
        super().__init__()
        self.axis = axis
        self. dtype = dtype
    
    def construct(self, input_tensor):
        return ops.extend.cumsum(input_tensor, axis, dtype)

# @test_utils.run_with_cell
# def cumsum_ext_forward_func(x, dim, douttype):
#     return ops.extend.cumsum(x, dim, douttype)

# @test_utils.run_with_cell
# def cumsum_ext_backward_func(x, dim, douttype):
#     return ops.grad(cumsum_ext_forward_func)(x, dim, douttype)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [mindspore.GRAPH_MODE, mindspore.PYNATIVE_MODE])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", [None, mstype.int32])
def test_ops_cumsum_ext_forward(context_mode, axis, dtype):
    """
    Feature: pyboost function.
    Description: test function cumsum forward.
    Expectation: expect correct result.
    """
    mindspore.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4), np.float32)
    cumsum_op = CumSum(axis, dtype)
    output = cumsum_op(Tensor(x))
    expect = generate_expect_forward_output(x, axis, output.asnumpy().dtype)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [mindspore.GRAPH_MODE, mindspore.PYNATIVE_MODE])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", [None, mstype.int32])
def test_ops_cumsum_ext_backward(context_mode, axis, dtype):
    """
    Feature: pyboost function.
    Description: test function onehot backward.
    Expectation: expect correct result.
    """
    mindspore.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4), np.float32)
    cumsum_op = CumSum(axis, dtype)
    output = ops.grad(cumsum_op)(Tensor(x))
    expect = generate_expect_backward_output(x, axis, dtype)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)