# Copyright 2023 Huawei Technologies Co., Ltd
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
from tests.mark_utils import arg_mark
from tests.st.utils import test_utils
from tests.st.common.multi_process_actuator import run_cases_multi_process
from tests.st.common.random_generator import generate_numpy_ndarray_by_randn
import mindspore as ms
from mindspore import ops, mint, jit, JitConfig, Tensor
from mindspore.ops import log, cos, cosh
from mindspore.mint import sin, sinc, log1p, sinh, cross
from mindspore.mint.special import log1p as special_log1p


def generate_random_input(shape, dtype):
    return np.random.randint(1, 10, size=shape).astype(dtype)


def generate_expect_forward_output(x):
    return np.log(x)


def generate_expect_backward_output(x):
    return np.reciprocal(x)


@test_utils.run_with_cell
def log_forward_func(x):
    return log(x)


def generate_random_input_1p(shape, dtype):
    # value must be greater than -1
    return np.random.rand(*shape).astype(dtype)


def log1p_expect_forward_func(x):
    return np.log1p(x)


@test_utils.run_with_cell
def log1p_forward_func(x):
    return log1p(x)


@test_utils.run_with_cell
def log1p_special_forward_func(x):
    return special_log1p(x)

@test_utils.run_with_cell
def log1p_backward_func(x):
    return ms.grad(log1p_forward_func, (0))(x)


@test_utils.run_with_cell
def log1p_vmap_func(x):
    return ops.vmap(log1p_forward_func)(x)


@test_utils.run_with_cell
def log2_forward_func(x):
    return mint.log2(x)


@test_utils.run_with_cell
def log2_backward_func(x):
    return ms.grad(log2_forward_func, (0))(x)


@test_utils.run_with_cell
def log10_forward_func(x):
    return mint.log10(x)


@test_utils.run_with_cell
def log10_backward_func(x):
    return ms.grad(log10_forward_func, (0))(x)


@test_utils.run_with_cell
def sin_forward_func(x):
    return sin(x)


@test_utils.run_with_cell
def sin_backward_func(x):
    return ms.grad(sin_forward_func, (0))(x)


@test_utils.run_with_cell
def sinc_forward_func(x):
    return sinc(x)


@test_utils.run_with_cell
def sinc_backward_func(x):
    return ms.grad(sinc_forward_func, (0))(x)


@test_utils.run_with_cell
def sinh_forward_func(x):
    return sinh(x)


@test_utils.run_with_cell
def sinh_backward_func(x):
    return ms.grad(sinh_forward_func, (0))(x)


@test_utils.run_with_cell
def cos_forward_func(x):
    return cos(x)


@test_utils.run_with_cell
def cos_backward_func(x):
    return ms.grad(cos_forward_func, (0))(x)


@test_utils.run_with_cell
def cosh_forward_func(x):
    return cosh(x)


@test_utils.run_with_cell
def cosh_backward_func(x):
    return ms.grad(cosh_forward_func, (0))(x)


def cross_forward_func(input1, other, dim=None):
    return cross(input1, other, dim)


def cross_backward_func(input1, other, dim=None):
    return ms.grad(cross_forward_func, (0, 1))(input1, other, dim)


def ops_log_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function log forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = log_forward_func(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


@test_utils.run_test_with_On
def ops_log1p_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function log1p forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    # forward
    x = generate_random_input_1p((2, 3, 4, 5), np.float32)
    output_f = log1p_forward_func(ms.Tensor(x))
    output_f_special = log1p_special_forward_func(ms.Tensor(x))
    expect_f = log1p_expect_forward_func(x)
    np.testing.assert_allclose(output_f.asnumpy(), expect_f, rtol=1e-3)
    np.testing.assert_allclose(output_f_special.asnumpy(), expect_f, rtol=1e-3, atol=1e-3)

    # backward
    x2 = np.random.rand(2, 3, 4, 5).astype(np.float32)
    output_b = log1p_backward_func(ms.Tensor(x2))
    expect_b = np.reciprocal(x2 + 1)
    np.testing.assert_allclose(output_b.asnumpy(), expect_b, rtol=1e-3, atol=1e-3)


def ops_log2_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function log2 forward and backward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4, 5), np.float32)
    if context_mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = log2_forward_func(ms.Tensor(x))
        output_grad = log2_backward_func(ms.Tensor(x))
    elif context_mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = log2_forward_func(ms.Tensor(x))
        output_grad = log2_backward_func(ms.Tensor(x))
    expect_forward = generate_expect_forward_output(x)
    expect_backward = generate_expect_backward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect_forward, rtol=1e-4)
    np.testing.assert_allclose(output_grad.asnumpy(), expect_backward, rtol=1e-4)


def ops_log10_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function log10 forward and backward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4, 5), np.float32)
    if context_mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = log10_forward_func(ms.Tensor(x))
        output_grad = log10_backward_func(ms.Tensor(x))
    elif context_mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = log10_forward_func(ms.Tensor(x))
        output_grad = log10_backward_func(ms.Tensor(x))
    expect_forward = generate_expect_forward_output(x)
    expect_backward = generate_expect_backward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect_forward, rtol=1e-4)
    np.testing.assert_allclose(output_grad.asnumpy(), expect_backward, rtol=1e-4)


def ops_sin_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function sin forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((64, 224), np.float32)
    output = sin_forward_func(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x2 = generate_random_input((2, 3, 4, 5), np.float32)
    output2 = sin_backward_func(ms.Tensor(x2))
    expect2 = generate_expect_backward_output(x2)
    np.testing.assert_allclose(output2.asnumpy(), expect2, rtol=1e-3)


def ops_sinc_forward_backward(mode):
    """
    Feature: pyboost function.
    Description: test function sinc forward and backward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4, 5), np.float32)
    if mode == 'pynative':
        ms.set_context(mode=ms.PYNATIVE_MODE)
        output = sinc_forward_func(ms.Tensor(x))
    else:
        output = (jit(sinc_forward_func, jit_config=JitConfig(jit_level="O0")))(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x = np.array([[1., 2., 3.], [4., 5., 6.]]).astype(np.float32)
    if mode == 'pynative':
        ms.set_context(mode=ms.PYNATIVE_MODE)
        output = sinc_backward_func(ms.Tensor(x))
    else:
        output = (jit(sinc_backward_func, jit_config=JitConfig(jit_level="O0")))(ms.Tensor(x))
    expect = np.array([[-1., 0.5, -0.3333], [0.25, -0.2, 0.166667]])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


def ops_sinh_forward_backward(mode):
    """
    Feature: pyboost function.
    Description: test function sinh forward and backward.
    Expectation: expect correct result.
    """
    x = generate_numpy_ndarray_by_randn((2, 3, 4, 5), np.float32, 'x')
    if mode == 'pynative':
        ms.set_context(mode=ms.PYNATIVE_MODE)
        output = sinh_forward_func(ms.Tensor(x))
    else:
        output = (jit(sinh_forward_func, jit_config=JitConfig(jit_level="O0")))(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x = np.array([[1., 2., 3.], [4., 5., 6.]]).astype(np.float32)
    if mode == 'pynative':
        ms.set_context(mode=ms.PYNATIVE_MODE)
        output = sinh_backward_func(ms.Tensor(x))
    else:
        output = (jit(sinh_backward_func, jit_config=JitConfig(jit_level="O0")))(ms.Tensor(x))
    expect = np.array([[1.543081, 3.762196, 10.067662], [27.308231, 74.20995, 201.71562]])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


def ops_cos_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function cos forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x1 = generate_random_input((64, 224), np.float32)
    output1 = cos_forward_func(ms.Tensor(x1))
    expect1 = generate_expect_forward_output(x1)
    np.testing.assert_allclose(output1.asnumpy(), expect1, rtol=1e-3, atol=1e-6)

    x2 = generate_random_input((384, 128), np.float32)
    output2 = cos_forward_func(ms.Tensor(x2))
    expect2 = generate_expect_forward_output(x2)
    np.testing.assert_allclose(output2.asnumpy(), expect2, rtol=1e-3, atol=1e-6)

    output1 = cos_backward_func(ms.Tensor(x1))
    expect1 = generate_expect_backward_output(x1)
    np.testing.assert_allclose(output1.asnumpy(), expect1, rtol=1e-3)

    output2 = cos_backward_func(ms.Tensor(x2))
    expect2 = generate_expect_backward_output(x2)
    np.testing.assert_allclose(output2.asnumpy(), expect2, rtol=1e-3)


def ops_cosh_forward_backward(mode):
    """
    Feature: pyboost function.
    Description: test function cosh forward and backward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4, 5), np.float32)
    if mode == 'pynative':
        ms.set_context(mode=ms.PYNATIVE_MODE)
        output = cosh_forward_func(ms.Tensor(x))
    else:
        output = (jit(cosh_forward_func, jit_config=JitConfig(jit_level="O0")))(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x = np.array([[1., 2., 3.], [4., 5., 6.]]).astype(np.float32)
    if mode == 'pynative':
        ms.set_context(mode=ms.PYNATIVE_MODE)
        output = cosh_backward_func(ms.Tensor(x))
    else:
        output = (jit(cosh_backward_func, jit_config=JitConfig(jit_level="O0")))(ms.Tensor(x))
    expect = np.array([[1.175201, 3.62682, 10.017875], [27.289917, 74.20321, 201.71315]])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


def ops_cross(mode, dtype, dim_value):
    """
    Feature: pyboost function.
    Description: test function cross forward.
    Expectation: expect correct result.
    """
    input1 = Tensor(np.array([[1, 2, 3], [3, 4, 5], [6, 7, 8], [3, 6, 9]]).astype(dtype))
    other = Tensor(np.array([[9, 7, 5], [3, 2, 1], [4, 6, 8], [2, 7, 5]]).astype(dtype))
    expect_forward = np.asarray([[-11, 22, -11], [-6, 12, -6], [8, -16, 8], [-33, 3, 9]]).astype(dtype)
    expect_grad_input = np.asarray([[2, -4, 2], [1, -2, 1], [-2, 4, -2], [2, 3, -5]]).astype(dtype)
    expect_grad_other = np.asarray([[1, -2, 1], [1, -2, 1], [1, -2, 1], [3, -6, 3]]).astype(dtype)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cross_forward_func(input1, other, dim_value)
        output_grad = cross_backward_func(input1, other, dim_value)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op_froward = ms.jit(cross_forward_func, jit_config=ms.JitConfig(jit_level="O0"))
        output = op_froward(input1, other, dim_value)
        op_backward = ms.jit(cross_backward_func, jit_config=ms.JitConfig(jit_level="O0"))
        output_grad = op_backward(input1, other, dim_value)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op_froward = ms.jit(cross_forward_func, jit_config=ms.JitConfig(jit_level="O2"))
        output = op_froward(input1, other, dim_value)
        op_backward = ms.jit(cross_backward_func, jit_config=ms.JitConfig(jit_level="O2"))
        output_grad = op_backward(input1, other, dim_value)
    np.testing.assert_allclose(output.asnumpy(), expect_forward, rtol=1e-3)
    np.testing.assert_allclose(output_grad[0].asnumpy(), expect_grad_input, rtol=1e-3)
    np.testing.assert_allclose(output_grad[1].asnumpy(), expect_grad_other, rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_ops_log_normal():
    """
    Feature: pyboost function.
    Description: test function log1p hand log forward and backward.
    Expectation: expect correct result.
    """
    testcase_list = []
    for param in [ms.GRAPH_MODE, ms.PYNATIVE_MODE]:
        for func in [ops_log_normal, ops_log1p_normal, ops_sin_normal, ops_cos_normal]:
            testcase_list.append((func, param))
    for param in ['pynative', 'KBK']:
        for func in [ops_log2_normal, ops_log10_normal, ops_sinc_forward_backward,
                     ops_sinh_forward_backward, ops_cosh_forward_backward]:
            testcase_list.append((func, param))
    for param1 in ['pynative', 'KBK', "graph"]:
        for param2 in [np.int8, np.int16, np.int32, np.int64, np.uint8, np.float64,
                       np.float32, np.float16, np.complex128]:
            for param3 in [-1, 1]:
                testcase_list.append((ops_cross, param1, param2, param3))
    print(len(testcase_list))
    result = run_cases_multi_process(testcase_list)
    assert "False" not in str(result)
