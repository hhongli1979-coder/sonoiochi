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

"""test where"""
import numpy as np
import pytest
import os
import mindspore.common.dtype as mstype
import mindspore as ms
from mindspore.ops.function import add_layernorm
from mindspore import nn, Tensor, context, JitConfig, ops
from tests.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    np.random.seed(0)
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(x1, x2, gamma, beta, eps=1e-5):
    res = x1 + x2
    meanOut = res.mean(1).reshape(2, 1)
    rstdOut = np.power((res.var(1).reshape(2, 1) + eps), -0.5)
    y = rstdOut * (res - meanOut) * gamma + beta
    return y, meanOut, rstdOut, res


def add_layernorm_forward_func(x1, x2, gamma, beta, epsilon, additionalOut):
    return add_layernorm(x1, x2, gamma, beta, epsilon, additionalOut)


def add_layernorm_backward_func(x1, x2, gamma, beta, epsilon, additionalOut):
    return ops.grad(add_layernorm_forward_func, (0, 2, 3))(x1, x2, gamma, beta, epsilon, additionalOut)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('tensor_type', [mstype.float32, mstype.float16, mstype.bfloat16])
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_add_layer_norm(tensor_type, context_mode):
    """
    Feature: test add_layernorm fusion in kbk mode
    Description: test add_layernorm.
    Expectation: the result is the same with aclnn version of two ops
    """
    ms.set_context(jit_level='O0')
    ms.context.set_context(mode=context_mode)
    x1 = generate_random_input((2, 3), np.float32)
    x2 = generate_random_input((2, 3), np.float32)
    gamma = np.ones([3]).astype(np.float32)
    beta = np.zeros([3]).astype(np.float32)
    x1_tensor = Tensor(x1, dtype=tensor_type)
    x2_tensor = Tensor(x2, dtype=tensor_type)
    gamma_tensor = Tensor(gamma, dtype=tensor_type)
    beta_tensor = Tensor(beta, dtype=tensor_type)
    
    output = add_layernorm(x1_tensor, x2_tensor, gamma_tensor, beta_tensor, 1e-5, False)
    output_grad = add_layernorm_backward_func(x1_tensor, x2_tensor, gamma_tensor, beta_tensor, 1e-5, False)
    expect = generate_expect_forward_output(x1, x2, gamma, beta)
    np.testing.assert_allclose(output[0].float().asnumpy(), expect[0], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(output[1].float().asnumpy(), expect[1], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(output[2].float().asnumpy(), expect[2], rtol=5e-3, atol=5e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('tensor_type', [mstype.float32, mstype.float16, mstype.bfloat16])
def test_add_layer_norm_dynamic_shape(tensor_type):
    """
    Feature: test add_layernorm fusion with dynamic shape inputs
    Description: test add_layernorm.
    Expectation: the result is the same with aclnn version of two ops
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x1 = generate_random_input((2, 3), np.float32)
    x2 = generate_random_input((2, 3), np.float32)
    x1_tensor = Tensor(x1, dtype=tensor_type)
    x2_tensor = Tensor(x2, dtype=tensor_type)

    x3 = generate_random_input((3, 4), np.float32)
    x4 = generate_random_input((3, 4), np.float32)
    x3_tensor = Tensor(x3, dtype=tensor_type)
    x4_tensor = Tensor(x4, dtype=tensor_type)

    gamma = np.ones([3]).astype(np.float32)
    beta = np.zeros([3]).astype(np.float32)
    gamma_tensor = Tensor(gamma, dtype=tensor_type)
    beta_tensor = Tensor(beta, dtype=tensor_type)

    test_cell = test_utils.to_cell_obj(add_layernorm_forward_func)
    TEST_OP(test_cell, [[x1_tensor, x2_tensor, gamma_tensor, beta_tensor, 1e-5, False], 
                        [x3_tensor, x4_tensor, gamma_tensor, beta_tensor, 1e-5, False]], 
                        "add_layernorm", disable_mode=["GRAPH_MODE"])
