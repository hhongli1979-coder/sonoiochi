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
from mindspore.ops import log, cos, cosh, swiglu
from mindspore.ops.auto_generate import apply_rotary_pos_emb_
from mindspore.mint import sin, sinc, log1p, sinh, cross, squeeze, transpose
from mindspore.mint.special import log1p as special_log1p
import mindspore.common.dtype as mstype
from mindspore import context
from mindspore import jit, JitConfig
from mindspore.mint.nn.functional import smooth_l1_loss
from mindspore.ops.function.nn_func import prompt_flash_attention
from mindspore.mint import expm1
from mindspore.mint.special import expm1 as special_expm1


@test_utils.run_with_cell
def hardswish_forward_func(x):
    return hardswish(x)


@test_utils.run_with_cell
def hardswish_backward_func(x):
    return ops.grad(hardswish_forward_func, (0))(x)

def generate_random_input(shape, dtype):
    return np.random.randint(1, 10, size=shape).astype(dtype)


def generate_random_input1(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

def generate_expect_forward_output1(x):
    return np.log(x)


def generate_expect_forward_output2(input_np, dim):
    in_np_0, in_np_1 = np.split(input_np, 2, axis=dim)
    input_0_cast = in_np_0.astype(np.float32)
    input_1_cast = in_np_1.astype(np.float32)
    expected = input_0_cast / (1 + np.exp(-input_0_cast))
    expected *= input_1_cast
    return expected


def generate_expect_forward_output4(x_np, target_np, reduction, beta):
    result = np.zeros_like(x_np, dtype=x_np.dtype)
    for index, _ in np.ndenumerate(x_np):
        abs_diff = np.abs(x_np[index] - target_np[index])
        if abs_diff < beta:
            result[index] = 0.5 * np.square(target_np[index] - x_np[index]).astype(x_np.dtype) / beta
        else:
            result[index] = abs_diff - 0.5 * beta
    if reduction == 'mean':
        return result.mean(axis=None)
    if reduction == 'sum':
        return result.sum(axis=None)
    return result


def generate_expect_backward_output1(x):
    return np.reciprocal(x)


def generate_expect_backward_output2(input_np, dim):
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    in_np_0, in_np_1 = np.split(input_np, 2, axis=dim)
    input_0_cast = in_np_0.astype(np.float32)
    input_1_cast = in_np_1.astype(np.float32)
    swish_input_0 = input_0_cast / (1 + np.exp(-input_0_cast))
    sigmoid_input_0 = sigmoid(input_0_cast)
    dSwish_input_0 = sigmoid_input_0 + input_0_cast * sigmoid_input_0 * (1 - sigmoid_input_0)
    d_in_np_0 = dSwish_input_0 * input_1_cast
    d_in_np_1 = swish_input_0
    return np.concatenate([d_in_np_0, d_in_np_1], axis=dim)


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
    expect = generate_expect_forward_output1(x)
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
    expect_forward = generate_expect_forward_output1(x)
    expect_backward = generate_expect_backward_output1(x)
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
    expect_forward = generate_expect_forward_output1(x)
    expect_backward = generate_expect_backward_output1(x)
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
    expect = generate_expect_forward_output1(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x2 = generate_random_input((2, 3, 4, 5), np.float32)
    output2 = sin_backward_func(ms.Tensor(x2))
    expect2 = generate_expect_backward_output1(x2)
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
    expect = generate_expect_forward_output1(x)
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
    expect = generate_expect_forward_output1(x)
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
    expect1 = generate_expect_forward_output1(x1)
    np.testing.assert_allclose(output1.asnumpy(), expect1, rtol=1e-3, atol=1e-6)

    x2 = generate_random_input((384, 128), np.float32)
    output2 = cos_forward_func(ms.Tensor(x2))
    expect2 = generate_expect_forward_output1(x2)
    np.testing.assert_allclose(output2.asnumpy(), expect2, rtol=1e-3, atol=1e-6)

    output1 = cos_backward_func(ms.Tensor(x1))
    expect1 = generate_expect_backward_output1(x1)
    np.testing.assert_allclose(output1.asnumpy(), expect1, rtol=1e-3)

    output2 = cos_backward_func(ms.Tensor(x2))
    expect2 = generate_expect_backward_output1(x2)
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
    expect = generate_expect_forward_output1(x)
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



def apply_rotary_pos_emb_exec(query, key, cos, sin):
    x1 = query[..., :64]
    x2 = query[..., 64:]
    concat = np.concatenate((-x2, x1), axis=-1)
    x2_mul = concat * sin
    x1_mul = query * cos
    res0 = x2_mul + x1_mul

    k1 = key[..., :64]
    k2 = key[..., 64:]
    concatk = np.concatenate((-k2, k1), axis=-1)
    x1k_mul = concatk * sin
    x2k_mul = key * cos
    res1 = x2k_mul + x1k_mul
    return res0, res1

@test_utils.run_with_cell
def moe_init_routing_forward_func(query, key, cos, sin, layout):
    batch_valid_length = ms.Tensor(np.ones((1, 1)), mstype.int32)
    return apply_rotary_pos_emb_(query, key, cos, sin, batch_valid_length, cos_format=layout)


def apply_rotary_pos_emb_case0(mode):
    """
    Feature: Test the apply_rotary_pos_emb_ calculate
    Description: Test the moe_init_routing ops in Ascend backend
    Expectation: The result match to the expect value.
    """
    # numpy input
    query_data = np.random.uniform(0, 1, [4, 1024, 16, 128]).astype(np.float16)

    key_data = np.random.uniform(0, 1, [4, 1024, 16, 128]).astype(np.float16)

    cos_data = np.random.uniform(0, 1, [4, 1024, 1, 128]).astype(np.float16)

    sin_data = np.random.uniform(0, 1, [4, 1024, 1, 128]).astype(np.float16)

    query_exec, key_exec = apply_rotary_pos_emb_exec(query_data, key_data, cos_data, sin_data)
    # tensor input
    query = ms.Tensor(query_data, ms.float16)
    key = ms.Tensor(key_data, ms.float16)
    cos = ms.Tensor(cos_data, ms.float16)
    sin = ms.Tensor(sin_data, ms.float16)
    batch_valid_length = ms.Tensor(np.ones((1, 1)), mstype.int32)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        query_ms, key_ms = apply_rotary_pos_emb_(query, key, cos, sin, batch_valid_length, cos_format=1)
    elif mode == 'KBK':
        context.set_context(mode=ms.GRAPH_MODE)
        query_ms, key_ms = (jit(apply_rotary_pos_emb_, jit_config=JitConfig(jit_level="O0")))\
            (query, key, cos, sin, batch_valid_length, cos_format=1)
    else:
        context.set_context(mode=ms.GRAPH_MODE)
        query_ms, key_ms = (jit(apply_rotary_pos_emb_, jit_config=JitConfig(jit_level="O2")))\
            (query, key, cos, sin, batch_valid_length, cos_format=1)

    np.testing.assert_allclose(query_ms.asnumpy(), query_exec, rtol=1e-3)
    np.testing.assert_allclose(key_ms.asnumpy(), key_exec, rtol=1e-3)


def conv2d(x, weight):
    op = ops.Conv2D(out_channel=32, kernel_size=3)
    return op(x, weight)


@test_utils.run_with_cell
def conv2d_forward_func(x, weight):
    return conv2d(x, weight)


@test_utils.run_with_cell
def conv2d_backward_func(x, weight):
    return ms.grad(conv2d_forward_func, (0, 1))(x, weight)


def conv2d_forward(mode):
    """
    Feature: Ops
    Description: test op conv2d and auto grad of op conv2d
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    x = Tensor(np.ones([10, 32, 32, 32]), ms.bfloat16)
    weight = Tensor(np.ones([32, 32, 3, 3]), ms.bfloat16)
    output = conv2d_forward_func(x, weight)
    assert output.shape == (10, 32, 30, 30)

    ## auto grad
    x = Tensor(np.ones([10, 32, 32, 32]), ms.bfloat16)
    weight = Tensor(np.ones([32, 32, 3, 3]), ms.bfloat16)
    grads = conv2d_backward_func(x, weight)
    dx, dw = grads
    print(f"dx: {dx}\ndw: {dw}")


@test_utils.run_with_cell
def swiglu_forward_func(x, dim):
    return swiglu(x, dim)


@test_utils.run_with_cell
def swiglu_backward_func(x, dim):
    return ms.grad(swiglu_forward_func, (0))(x, dim)


@test_utils.run_test_with_On
def ops_swiglu_normal(context_mode, dim):
    """
    Feature: pyboost function.
    Description: test function swiglu forward and backward.
    Expectation: expect correct result.
    """
    ms.set_context(jit_level='O0')
    ms.context.set_context(mode=context_mode)
    # forward
    dim = dim
    x_np = generate_random_input((2, 3, 4, 6), np.float32)
    x_ms = Tensor(x_np, ms.float32)
    out_ms = swiglu_forward_func(x_ms, dim)
    out_expect = generate_expect_forward_output2(x_np, dim)
    np.testing.assert_allclose(out_ms.asnumpy(), out_expect, atol=1e-4, rtol=1e-4)

    # backward
    out_grad_ms = swiglu_backward_func(x_ms, dim)
    out_grad_expect = generate_expect_backward_output2(x_np, dim)
    np.testing.assert_allclose(out_grad_ms.asnumpy(), out_grad_expect, atol=1e-4, rtol=1e-4)


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

@test_utils.run_with_cell
def squeeze_forward_func(x, dim):
    return squeeze(x, dim)


@test_utils.run_with_cell
def squeeze_backward_func(x, dim):
    return ms.grad(squeeze_forward_func, (0))(x, dim)


@test_utils.run_with_cell
def squeeze_vmap_func(x, dim):
    return ops.vmap(squeeze_forward_func, in_axes=(0, None), out_axes=0)(x, dim)


@test_utils.run_test_with_On
def ops_squeeze_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function squeeze forward and backward.
    Expectation: expect correct result.
    """
    ms.set_context(jit_level='O0')
    ms.context.set_context(mode=context_mode)
    # forward
    # int
    x = Tensor(np.array([[[2, 2], [2, 2]]]), ms.float32)
    dim = 0
    out = squeeze_forward_func(x, dim)
    expect = [[2., 2.], [2., 2.]]
    np.testing.assert_allclose(out.asnumpy(), expect, rtol=1e-3)
    # tuple(ints)
    x1 = Tensor(np.array([[[[2, 2]], [[2, 2]]]]), ms.float32)
    dim1 = (0, -2)
    out1 = squeeze_forward_func(x1, dim1)
    expect1 = [[2., 2.], [2., 2.]]
    np.testing.assert_allclose(out1.asnumpy(), expect1, rtol=1e-3)

    # backward
    output_b = squeeze_backward_func(ms.Tensor(x), dim)
    expect_b = [[[1., 1.], [1., 1.]]]
    np.testing.assert_allclose(output_b.asnumpy(), expect_b, rtol=1e-3)


@test_utils.run_with_cell
def smooth_l1_loss_forward_func(inputx, target, reduction="mean", beta=1.0):
    return smooth_l1_loss(inputx, target, reduction, beta)


@test_utils.run_with_cell
def smooth_l1_loss_backward_func(inputx, target, reduction="mean", beta=1.0):
    grad_op = ms.grad(smooth_l1_loss_forward_func, (0, 1))
    return grad_op(inputx, target, reduction, beta)


@test_utils.run_with_cell
def smooth_l1_loss_vmap_func(inputx, target, reduction="mean", beta=1.0):
    return ops.vmap(smooth_l1_loss_forward_func, in_axes=(0, 0, None, None),
                    out_axes=(0))(inputx, target, reduction, beta)


def ops_smooth_l1_loss_normal(mode, reduction):
    """
    Feature: pyboost function.
    Description: test function smooth_l1_loss forward and backward.
    Expectation: expect correct result.
    """
    inputx_f = generate_random_input((2, 3, 4, 5), np.float32)
    target_f = generate_random_input((2, 3, 4, 5), np.float32)
    beta_f = 6.7

    np.random.seed(42)
    inputx_b = generate_random_input((20,), np.float32)
    target_b = generate_random_input((20,), np.float32)
    beta_b = 2.3

    expect_forward = generate_expect_forward_output4(inputx_f, target_f, reduction, beta_f)
    expect_backward = generate_expect_backward_output1(reduction)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = smooth_l1_loss_forward_func(ms.Tensor(inputx_f), ms.Tensor(target_f), reduction, beta_f)
        output_backward = smooth_l1_loss_backward_func(ms.Tensor(inputx_b), ms.Tensor(target_b), reduction, beta_b)

    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op_froward = ms.jit(smooth_l1_loss_forward_func, jit_config=ms.JitConfig(jit_level="O0"))
        output_forward = op_froward(ms.Tensor(inputx_f), ms.Tensor(target_f), reduction, beta_f)
        op_backward = ms.jit(smooth_l1_loss_backward_func, jit_config=ms.JitConfig(jit_level="O0"))
        output_backward = op_backward(ms.Tensor(inputx_b), ms.Tensor(target_b), reduction, beta_b)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op_froward = ms.jit(smooth_l1_loss_forward_func, jit_config=ms.JitConfig(jit_level="O2"))
        output_forward = op_froward(ms.Tensor(inputx_f), ms.Tensor(target_f), reduction, beta_f)
        op_backward = ms.jit(smooth_l1_loss_backward_func, jit_config=ms.JitConfig(jit_level="O2"))
        output_backward = op_backward(ms.Tensor(inputx_b), ms.Tensor(target_b), reduction, beta_b)

    np.testing.assert_allclose(output_forward.asnumpy(), expect_forward, rtol=1e-3)
    np.testing.assert_allclose(output_backward[0].asnumpy(), expect_backward[0], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(output_backward[1].asnumpy(), expect_backward[1], rtol=1e-3, atol=1e-3)


@test_utils.run_with_cell
def prompt_flash_attention_forward_func(query, key, value, attn_mask, actual_seq_lengths,
                                        actual_seq_lengths_kv, pse_shift,
                                        deq_scale1, quant_scale1, deq_scale2, quant_scale2, quant_offset2, num_heads,
                                        scale_value=1.0, pre_tokens=2147483647, next_tokens=0, input_layout='BSH',
                                        num_key_value_heads=0, sparse_mode=0, inner_precise=1):
    return prompt_flash_attention(query, key, value, attn_mask, actual_seq_lengths, actual_seq_lengths_kv, pse_shift,
                                  deq_scale1, quant_scale1, deq_scale2, quant_scale2, quant_offset2, num_heads,
                                  scale_value, pre_tokens, next_tokens, input_layout,
                                  num_key_value_heads, sparse_mode, inner_precise)


def ops_prompt_flash_attention_normal(mode, dtype, input_layout):
    """
    Feature: Pyboost function.
    Description: Test function flash attention score forward and backward.
    Expectation: Correct result.
    """
    if mode == ms.GRAPH_MODE:
        ms.set_context(jit_level='O0')
    ms.context.set_context(mode=mode, device_target="Ascend")
    query = np.array([[[[-0.22983274, 0.52305974, -0.24619523, -0.68436081, -0.6159003,
                         -0.29813264, -0.30243467, -0.86161009, 0.3531674, 0.29330656,
                         0.49375594, 0.18899898, 0.27588086, -0.07713666, 0.02064493,
                         -0.54287771]]]])
    key = np.array([[[[0.54226112, -0.77507697, -0.43685387, 0.92910044, 0.18111083,
                       0.87586272, 0.12202536, -0.04840969, -0.68629483, 0.67655794,
                       -0.47323952, 0.94174782, -0.51611285, -0.2766026, 0.35866267,
                       0.26934939]]]])
    value = np.array([[[[-0.42552355, 0.64300023, -0.60108409, 0.45352306, -0.3664402,
                         -0.42133802, 0.26913729, 0.23181166, 0.02401428, -0.5889721,
                         -0.05283948, 0.0316619, 0.95860307, -0.30445275, -0.83552493,
                         0.38094309]]]])
    if input_layout == "BSH":
        query = np.squeeze(query, axis=0)
        key = np.squeeze(key, axis=0)
        value = np.squeeze(value, axis=0)
    ms_query = Tensor(query, dtype=dtype)
    ms_key = Tensor(key, dtype=dtype)
    ms_value = Tensor(value, dtype=dtype)
    attn_mask = None
    actual_seq_lengths = None
    actual_seq_lengths_kv = None
    num_heads = 1
    scale_value = 1.0
    pre_tokens = 2147483647
    next_tokens = 0
    input_layout = input_layout
    num_key_value_heads = 1
    sparse_mode = 0
    inner_precise = 1
    actual_output = prompt_flash_attention_forward_func(ms_query, ms_key, ms_value, attn_mask,
                                                        actual_seq_lengths, actual_seq_lengths_kv, None,
                                                        None, None, None, None, None, num_heads,
                                                        scale_value, pre_tokens, next_tokens, input_layout,
                                                        num_key_value_heads, sparse_mode, inner_precise)
    rtol = atol = 1e-3
    if dtype == mstype.bfloat16:
        rtol = atol = 4e-3
        actual_output = actual_output.float()

    expect_output = np.array([[[[-0.4255, 0.643, -0.601, 0.4536, -0.3665, -0.4214, 0.269,\
                            0.2318, 0.02402, -0.589, -0.05283, 0.03165, 0.9585, -0.3044, -0.8354, 0.3809]]]])
    if input_layout == "BSH":
        expect_output = np.squeeze(expect_output, axis=0)
    np.testing.assert_allclose(actual_output.asnumpy(), expect_output, rtol=rtol, atol=atol)


@test_utils.run_with_cell
def transpose_forward_func(x, dim0, dim1):
    return transpose(x, dim0, dim1)


@test_utils.run_with_cell
def transpose_backward_func(x, dim0, dim1):
    return ms.grad(transpose_forward_func, (0))(x, dim0, dim1)


@test_utils.run_test_with_On
def ops_transpose_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function transpose forward and backward.
    Expectation: expect correct result.
    """
    ms.set_context(jit_level='O0')
    ms.context.set_context(mode=context_mode)
    # forward
    x = ms.Tensor(np.arange(12).reshape(2, 3, 2).astype(np.float32))
    output_f1 = transpose_forward_func(x, 0, 1)
    expect_f1 = np.array([[[0., 1.], [6., 7.]], [[2., 3.], [8., 9.]], [[4., 5.], [10., 11.]]]).astype(np.float32)
    np.testing.assert_allclose(output_f1.asnumpy(), expect_f1, rtol=1e-3)

    # backward
    output_b = transpose_backward_func(x, 0, 1)
    expect_b = np.ones((2, 3, 2)).astype(np.float32)
    np.testing.assert_allclose(output_b.asnumpy(), expect_b, rtol=1e-3)


@test_utils.run_with_cell
def expm1_forward_func(x):
    return expm1(x)

@test_utils.run_with_cell
def expm1_special_forward_func(x):
    return special_expm1(x)

@test_utils.run_with_cell
def expm1_backward_func(x):
    return ms.grad(expm1_forward_func, (0))(x)


@test_utils.run_with_cell
def expm1_vmap_func(x):
    return ops.vmap(expm1_forward_func)(x)


def expm1_expect_forward_func(x):
    return np.expm1(x)




@test_utils.run_test_with_On
def ops_expm1_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function expm1 forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    # forward
    x = generate_numpy_ndarray_by_randn((2, 3, 4, 5), np.float32, 'x')
    output_f = expm1_forward_func(ms.Tensor(x))
    output_f_special = expm1_special_forward_func(ms.Tensor(x))
    expect_f = expm1_expect_forward_func(x)
    np.testing.assert_allclose(output_f.asnumpy(), expect_f, rtol=1e-3)
    np.testing.assert_allclose(output_f_special.asnumpy(), expect_f, rtol=1e-3)

    # backward
    x2 = np.random.randn(2, 3, 4, 5).astype(np.float32)
    output_b = expm1_backward_func(ms.Tensor(x2))
    expect_b = np.expm1(x2) + 1
    np.testing.assert_allclose(output_b.asnumpy(), expect_b, rtol=1e-3)


@test_utils.run_test_with_On
def ops_hardswish_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function hardswish forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    # forward
    x = generate_random_input1((2, 3, 4, 5), np.float32)
    output_f = hardswish_forward_func(ms.Tensor(x))
    expect_f = hardswish_expect_forward_func(x)
    np.testing.assert_allclose(output_f.asnumpy(), expect_f, rtol=1e-3)

    # backward
    x2 = np.array([-1, -2, 0, 2, 1]).astype('float32')
    output_b = hardswish_backward_func(ms.Tensor(x2))
    expect_b = np.array([0.16666667, -0.16666667, 0.5, 1.1666666, 0.8333333])
    np.testing.assert_allclose(output_b.asnumpy(), expect_b, rtol=1e-3)

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_ops_log_normal():
    """
    Feature: pyboost function.
    Description: test function log1p hand log forward and backward.
    Expectation: expect correct result.
    """
    testcase_list = []
    for param in [ms.GRAPH_MODE, ms.PYNATIVE_MODE]:
        for func in [ops_log_normal, ops_log1p_normal, conv2d_forward, ops_squeeze_normal, ops_transpose_normal, ops_expm1_normal]:
            testcase_list.append((func, param))
        for dim in [0, 2, -1]:
            testcase_list.append((ops_swiglu_normal, param, dim))

    result = run_cases_multi_process(testcase_list)
    print(f"{result.count(True)} {len(result)}")
    assert "False" not in str(result)


