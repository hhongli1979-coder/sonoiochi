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
import numpy as np
import pytest

import mindspore as ms
from mindspore import mint, Tensor
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(x, dim=None, keepdim=False):
    return (mint.amin(x, dim=dim, keepdim=keepdim), mint.amax(x, dim=dim, keepdim=keepdim))


def aminmax_forward_func(x, dim=None, keepdim=False):
    return mint.aminmax(x, dim=dim, keepdim=keepdim)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_aminmax_ext_normal(mode):
    """
    Feature: mint.aminmax
    Description: Verify the result of mint.aminmax
    Expectation: success
    """
    ms.set_context(jit_level='O0')
    ms.context.set_context(mode=mode)
    x = generate_random_input((2, 3, 1), np.float32)
    dim = 1
    keepdim = False
    expect_output = generate_expect_forward_output(Tensor(x), dim, keepdim)
    output = aminmax_forward_func(Tensor(x), dim, keepdim)

    np.testing.assert_allclose(output[0].asnumpy(), expect_output[0].asnumpy(), rtol=1e-5)
    np.testing.assert_allclose(output[1].asnumpy(), expect_output[1].asnumpy(), rtol=1e-5)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_aminmax_ext_dynamic():
    """
    Feature: Test aminmax with dynamic shape in graph mode using TEST_OP.
    Description: call mint.aminmax with valid input and index.
    Expectation: return the correct value.
    """
    x1 = generate_random_input((2, 3), np.float32)
    x2 = generate_random_input((3, 4, 2), np.float32)
    TEST_OP(aminmax_forward_func, [[Tensor(x1)], [Tensor(x2)]], 'aminmax',
            disable_mode=['GRAPH_MODE'], disable_grad=True, disable_yaml_check=True)
