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
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, JitConfig
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


def generate_random_input(shape):
    return np.random.randn(*shape).astype(np.float32)


def generate_expect_forward_output(x, min_val, max_val):
    return np.minimum(np.maximum(min_val, x), max_val)


def generate_expect_backward_output(x, min_val, max_val):
    return np.where(((min_val < x) & (x < max_val)), 1., 0.)


class Hardtanh(ms.nn.Cell):
    def __init__(self):
        super().__init__()
        self.op = mint.nn.functional.hardtanh

    def construct(self, x, min_val=-1.0, max_val=1.0, inplace=False):
        z = x + 0
        return self.op(z, min_val=min_val, max_val=max_val, inplace=inplace)


def hardtanh_forward_func(x, min_val, max_val, inplace=False):
    return Hardtanh()(x, min_val, max_val, inplace)


def hardtanh_backward_func(x, min_val, max_val, inplace=False):
    return ms.ops.grad(Hardtanh(), (0))(x, min_val, max_val, inplace)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hardtanh_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function hardtanh
    Expectation: expect correct result.
    """
    x_np = generate_random_input((2, 3))
    min_val = -1.0
    max_val = 4.0
    expect = generate_expect_forward_output(x_np, min_val, max_val)
    expect_grad = generate_expect_backward_output(x_np, min_val, max_val)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = hardtanh_forward_func(ms.Tensor(x_np, dtype=ms.float32), min_val, max_val)
        output_grad = hardtanh_backward_func(ms.Tensor(x_np, dtype=ms.float32), min_val, max_val)
        inplace_x = hardtanh_forward_func(ms.Tensor(x_np, dtype=ms.float32), min_val, max_val, inplace=True)
        inplace_grad = hardtanh_backward_func(ms.Tensor(x_np, dtype=ms.float32), min_val, max_val, inplace=True)
    else:
        output = (jit(hardtanh_forward_func, jit_config=JitConfig(jit_level="O0")))(
            ms.Tensor(x_np, dtype=ms.float32), min_val, max_val)
        output_grad = (jit(hardtanh_backward_func, jit_config=JitConfig(jit_level="O0")))(
            ms.Tensor(x_np, dtype=ms.float32), min_val, max_val)
        inplace_x = (jit(hardtanh_forward_func, jit_config=JitConfig(jit_level="O0")))(
            ms.Tensor(x_np, dtype=ms.float32), min_val, max_val, inplace=True)
        inplace_grad = (jit(hardtanh_backward_func, jit_config=JitConfig(jit_level="O0")))(
            ms.Tensor(x_np, dtype=ms.float32), min_val, max_val, inplace=True)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(output_grad.asnumpy(), expect_grad, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(inplace_x.asnumpy(), expect, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(inplace_grad.asnumpy(), expect_grad, rtol=1e-5, atol=1e-5, equal_nan=True)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_hardtanh_dynamic_shape():
    """
    Feature: dynamic shape forward, backward features.
    Description: test hardtanh forward with dynamic shape.
    Expectation: expect correct result.
    """
    x1_np = generate_random_input((3, 4, 5))
    min_val_1 = -2
    max_val_1 = 4
    x2_np = generate_random_input((3, 7, 8, 3))
    min_val_2 = -3
    max_val_2 = 3
    TEST_OP(hardtanh_forward_func,
            [[ms.Tensor(x1_np), min_val_1, max_val_1], [ms.Tensor(x2_np), min_val_2, max_val_2]], '',
            disable_yaml_check=True, disable_input_check=True, disable_mode=['GRAPH_MODE'])
    TEST_OP(hardtanh_forward_func, [[ms.Tensor(x1_np), min_val_1, max_val_1, True],
                                    [ms.Tensor(x2_np), min_val_2, max_val_2, True]], '',
            disable_yaml_check=True, disable_input_check=True, disable_mode=['GRAPH_MODE'])
    TEST_OP(hardtanh_forward_func, [[ms.Tensor(x1_np), min_val_1, max_val_1, False],
                                    [ms.Tensor(x2_np), min_val_2, max_val_2, True]], '',
            disable_yaml_check=True, disable_input_check=True, disable_mode=['GRAPH_MODE'])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hardtanh_bfloat16(mode):
    """
    Feature: test hardtanh functional API.
    Description: testcase for hardtanh functional API.
    Expectation: the result match with expected result.
    """
    x_np = ms.Tensor(generate_random_input((2, 3, 4)), dtype=ms.bfloat16).float().asnumpy()
    min_val = -2
    max_val = 4
    expect = generate_expect_forward_output(x_np, min_val, max_val)
    expect_grad = generate_expect_backward_output(x_np, min_val, max_val)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = hardtanh_forward_func(ms.Tensor(x_np, dtype=ms.bfloat16), min_val, max_val)
        output_grad = hardtanh_backward_func(ms.Tensor(x_np, dtype=ms.bfloat16), min_val, max_val)
        inplace_x = hardtanh_forward_func(ms.Tensor(x_np, dtype=ms.bfloat16), min_val, max_val, inplace=True)
        inplace_grad = hardtanh_backward_func(ms.Tensor(x_np, dtype=ms.bfloat16), min_val, max_val, inplace=True)
    else:
        output = (jit(hardtanh_forward_func, jit_config=JitConfig(jit_level="O0")))(
            ms.Tensor(x_np, dtype=ms.bfloat16), min_val, max_val)
        output_grad = (jit(hardtanh_backward_func, jit_config=JitConfig(jit_level="O0")))(
            ms.Tensor(x_np, dtype=ms.bfloat16), min_val, max_val)
        inplace_x = (jit(hardtanh_forward_func, jit_config=JitConfig(jit_level="O0")))(
            ms.Tensor(x_np, dtype=ms.bfloat16), min_val, max_val, inplace=True)
        inplace_grad = (jit(hardtanh_backward_func, jit_config=JitConfig(jit_level="O0")))(
            ms.Tensor(x_np, dtype=ms.bfloat16), min_val, max_val, inplace=True)
    np.allclose(output.float().asnumpy(), expect, 4e-3, 4e-3, equal_nan=True)
    np.allclose(output_grad.float().asnumpy(), expect_grad, 4e-3, 4e-3, equal_nan=True)
    np.testing.assert_allclose(inplace_x.float().asnumpy(), expect, rtol=4e-3, atol=4e-3, equal_nan=True)
    np.testing.assert_allclose(inplace_grad.float().asnumpy(), expect_grad, rtol=4e-3, atol=4e-3, equal_nan=True)
