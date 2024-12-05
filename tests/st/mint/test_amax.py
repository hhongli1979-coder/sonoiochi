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
import mindspore as ms
from mindspore import ops, mint, jit, JitConfig
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(x, dim=(), keepdim=False):
    return mint.max(x, dim=dim, keepdim=keepdim)[0]


def generate_expect_backward_output(x, dim=(), keepdim=False):
    grad = ops.grad(ops.amax)(x, dim, keepdim)
    return grad


def amax_forward_func(x, dim=(), keepdim=False):
    return mint.amax(x, dim, keepdim)


def amax_backward_func(x, dim=None, keepdim=False):
    return ms.grad(amax_forward_func)(x, dim, keepdim)



@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_amax_forward_backward(mode):
    """
    Feature: standard forward, backward features.
    Description: test function amax.
    Expectation: expect correct result.
    """
    x = generate_random_input((4, 5), np.float32)
    dim = 1
    keepdim = False
    expect = generate_expect_forward_output(ms.Tensor(x), dim, keepdim)
    expect_grad = generate_expect_backward_output(ms.Tensor(x), dim, keepdim)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = amax_forward_func(ms.Tensor(x), dim, keepdim)
        output_grad = amax_backward_func(ms.Tensor(x), dim, keepdim)
    else:
        output = (jit(amax_forward_func, jit_config=JitConfig(jit_level="O0")))(ms.Tensor(x), dim, keepdim)
        output_grad = (jit(amax_backward_func, jit_config=JitConfig(jit_level="O0")))(ms.Tensor(x), dim, keepdim)

    np.testing.assert_allclose(output.asnumpy(), expect.asnumpy(), rtol=1e-5)
    np.testing.assert_allclose(output_grad.asnumpy(), expect_grad.asnumpy(), rtol=1e-5)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_f_amax_dynamic():
    """
    Feature: dynamic shape forward, backward features.
    Description:  test amax forward with dynamic shape.
    Expectation: expect correct result.
    """
    tensor_1 = generate_random_input((2, 3), np.float32)
    tensor_2 = generate_random_input((3, 4, 5), np.float32)

    TEST_OP(mint.amax, [[ms.Tensor(tensor_1)], [ms.Tensor(tensor_2)]], '', disable_input_check=True,
            disable_yaml_check=True, disable_mode=['GRAPH_MODE'])
