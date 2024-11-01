# Copyright 2024 Huawei Technocasties Co., Ltd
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
from mindspore import ops
from mindspore.mint import as_strided, as_strided_grad
import mindspore as ms
import tests.st.utils.test_utils as test_utils
from tests.mark_utils import arg_mark
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(x_np, shape, stride):
    # 少了个条件：storage_offset 这个
    return np.lib.stride_tricks.as_strided(x_np, shape, stride)


@test_utils.run_with_cell
def as_strided_forward_func(inputx, size, stride, storage_offset=None):
    return as_strided(inputx, size, stride, storage_offset)


@test_utils.run_with_cell
def as_strided_backward_func(inputx, size, stride, storage_offset=None):
    grad_op = ms.grad(as_strided_forward_func, (0))
    return grad_op(inputx, size, stride, storage_offset)

# 不一定有，看下
@test_utils.run_with_cell
def as_strided_vmap_func(inputx, size, stride, storage_offset=None):
    return ops.vmap(as_strided_forward_func, in_axes=(0, 0, None, None),
                    out_axes=(0))(inputx, size, stride, storage_offset)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b', 'platform_gpu', 'cpu_linux', 'cpu_windows',
                      'cpu_macos'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("mode", ["pynative", "KBK", "graph"])
def test_ops_as_strided_normal(mode, stride):
    """
    Feature: pyboost function.
    Description: test function as_strided forward and backward.
    Expectation: expect correct result.
    """
    inputx_f = generate_random_input((2, 3, 4, 5), np.float32)
    size_f = (2, 3, 4)
    stride = (1, 2, 3)
    storage_offset_f = None

    inputx_b = generate_random_input((20,), np.float32)
    size_b = generate_random_input((20,), np.float32)
    storage_offset_b = 2.3

    # expect_forward = generate_expect_forward_output(inputx_f, size_f, stride, storage_offset_f)
    expect_forward = generate_expect_forward_output(inputx_f, size_f, stride)
    # expect_backward = generate_expect_backward_output(stride)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = as_strided_forward_func(ms.Tensor(inputx_f), ms.Tensor(size_f), stride, storage_offset_f)
        # output_backward = as_strided_backward_func(ms.Tensor(inputx_b), ms.Tensor(size_b), stride, storage_offset_b)

    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op_froward = ms.jit(as_strided_forward_func, jit_config=ms.JitConfig(jit_level="O0"))
        output_forward = op_froward(ms.Tensor(inputx_f), ms.Tensor(size_f), stride, storage_offset_f)
        # op_backward = ms.jit(as_strided_backward_func, jit_config=ms.JitConfig(jit_level="O0"))
        # output_backward = op_backward(ms.Tensor(inputx_b), ms.Tensor(size_b), stride, storage_offset_b)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        output_forward = as_strided_forward_func(ms.Tensor(inputx_f), ms.Tensor(size_f), stride, storage_offset_f)
        # output_backward = as_strided_backward_func(ms.Tensor(inputx_b), ms.Tensor(size_b), stride, storage_offset_b)

    np.testing.assert_allclose(output_forward.asnumpy(), expect_forward, rtol=1e-3)
    # np.testing.assert_allclose(output_backward[0].asnumpy(), expect_backward[0], rtol=1e-3, atol=1e-3)
    # np.testing.assert_allclose(output_backward[1].asnumpy(), expect_backward[1], rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("mode", ["pynative", "KBK", "graph"])
@pytest.mark.parametrize("stride", ["mean", "sum", "none"])
def test_ops_as_strided_bf16(mode, stride):
    """
    Feature: pyboost function.
    Description: test function as_strided forward(bf16).
    Expectation: expect correct result.
    """
    inputx = generate_random_input((5, 6, 7, 8), np.float32)
    size = generate_random_input((5, 6, 7, 8), np.float32)
    inputx_tensor = ms.Tensor(inputx, dtype=ms.bfloat16)
    size_tensor = ms.Tensor(size, dtype=ms.bfloat16)
    storage_offset = 1.2
    expect = generate_expect_forward_output(inputx, size, stride, storage_offset)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = as_strided_forward_func(inputx_tensor, size_tensor, stride, storage_offset)
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op_froward = ms.jit(as_strided_forward_func, jit_config=ms.JitConfig(jit_level="O0"))
        output = op_froward(inputx_tensor, size_tensor, stride, storage_offset)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        output = as_strided_forward_func(inputx_tensor, size_tensor, stride, storage_offset)
    np.testing.assert_allclose(output.float().asnumpy(), expect, rtol=4e-3, atol=1e-2)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b', 'platform_gpu', 'cpu_linux', 'cpu_windows',
                      'cpu_macos'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("mode", ["pynative", "KBK", "graph"])
@pytest.mark.parametrize("stride", ["mean", "sum", "none"])
def test_ops_as_strided_vmap(mode, stride):
    """
    Feature: pyboost function.
    Description: test function as_strided vmap feature.
    Expectation: expect correct result.
    """
    inputx = generate_random_input((2, 3, 4, 5), np.float32)
    size = generate_random_input((2, 3, 4, 5), np.float32)
    storage_offset = 2.3
    expect = []
    for s_x_np, s_y_np in zip(inputx, size):
        # np_out = generate_expect_forward_output(s_x_np, s_y_np, stride, storage_offset)
        np_out = generate_expect_forward_output(s_x_np, s_y_np, stride)
        expect.append(np_out)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = as_strided_vmap_func(ms.Tensor(inputx), ms.Tensor(size), stride, storage_offset)

    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op_froward = ms.jit(as_strided_vmap_func, jit_config=ms.JitConfig(jit_level="O0"))
        output = op_froward(ms.Tensor(inputx), ms.Tensor(size), stride, storage_offset)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        output = as_strided_vmap_func(ms.Tensor(inputx), ms.Tensor(size), stride, storage_offset)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b', 'platform_gpu', 'cpu_linux', 'cpu_windows',
                      'cpu_macos'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("stride", ["mean", "sum", "none"])
def test_ops_as_strided_dynamic_shape(stride):
    """
    Feature: pyboost function.
    Description: test function as_strided forward with dynamic shape.
    Expectation: expect correct result.
    """
    x1 = ms.Tensor(np.random.rand(7, 8, 9).astype(np.float32))
    size1 = ms.Tensor(generate_random_input((7, 8, 9), np.float32))
    storage_offset1 = 1.1

    x2 = ms.Tensor(np.random.rand(9, 8).astype(np.float32))
    size2 = ms.Tensor(generate_random_input((9, 8), np.float32))
    storage_offset2 = 2.1

    TEST_OP(as_strided_forward_func, [[x1, size1, stride, storage_offset1], [x2, size2, stride, storage_offset2]],
            "as_strided", disable_input_check=True)
