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
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, mint
import tests.st.utils.test_utils as test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


def generate_random_input(shape, dtype):
    return np.random.randint(1, 10, size=shape).astype(dtype)

def generate_expect_forward_output(x, shifts, dims):
    return np.roll(x, shifts, dims)

def generate_expect_backward_output(shifts, dims, grad):
    if isinstance(shifts, (tuple, list)):
        neg_shifts = [-i for i in shifts]
    else:
        neg_shifts = -shifts
    return np.roll(grad, neg_shifts, dims)

@test_utils.run_with_cell
def roll_forward_func(x, shifts, dims):
    return mint.roll(x, shifts, dims)

@test_utils.run_with_cell
def roll_backward_func(x, shifts, dims, grad):
    return ops.GradOperation(sens_param=True, get_all=True)(roll_forward_func)(x, shifts, dims, grad)
    #return ops.grad(roll_forward_func, (0, 1, 2))(x, shifts, dims)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ops_roll_ext_forward0(mode):
    """
    Feature: pyboost function.
    Description: test function roll_ext forward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 3
    dims = None

    expect_out = generate_expect_forward_output(x, shifts, dims)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        out = roll_forward_func(Tensor(x), shifts, dims)
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op = ms.jit(roll_forward_func, jit_config=ms.JitConfig(jit_level="O0"))
        out = op(Tensor(x), shifts, dims)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        out = roll_forward_func(Tensor(x), shifts, dims)

    np.testing.assert_allclose(out.asnumpy(), expect_out, rtol=1e-3)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ops_roll_ext_forward1(mode):
    """
    Feature: pyboost function.
    Description: test function roll_ext forward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 3
    dims = 1

    expect_out = generate_expect_forward_output(x, shifts, dims)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        out = roll_forward_func(Tensor(x), shifts, dims)
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op = ms.jit(roll_forward_func, jit_config=ms.JitConfig(jit_level="O0"))
        out = op(Tensor(x), shifts, dims)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        out = roll_forward_func(Tensor(x), shifts, dims)

    np.testing.assert_allclose(out.asnumpy(), expect_out, rtol=1e-3)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ops_roll_ext_forward2(mode):
    """
    Feature: pyboost function.
    Description: test function roll_ext forward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = (3, 2)
    dims = (1, 2)

    expect_out = generate_expect_forward_output(x, shifts, dims)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        out = roll_forward_func(Tensor(x), shifts, dims)
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op = ms.jit(roll_forward_func, jit_config=ms.JitConfig(jit_level="O0"))
        out = op(Tensor(x), shifts, dims)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        out = roll_forward_func(Tensor(x), shifts, dims)

    np.testing.assert_allclose(out.asnumpy(), expect_out, rtol=1e-3)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_roll_ext_backward0(mode):
    """
    Feature: pyboost function.
    Description: test function roll_ext backward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = (3, 2)
    dims = (1, 2)
    grad = generate_random_input((2, 3, 4), np.float32)

    expect_dout = generate_expect_backward_output(shifts, dims, grad)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        dout = roll_backward_func(Tensor(x), shifts, dims, Tensor(grad))
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op = ms.jit(roll_backward_func, jit_config=ms.JitConfig(jit_level="O0"))
        dout = op(Tensor(x), shifts, dims, Tensor(grad))
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        dout = roll_backward_func(Tensor(x), shifts, dims, Tensor(grad))

    np.testing.assert_allclose(dout[0].asnumpy(), expect_dout, rtol=1e-3)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_roll_ext_backward1(mode):
    """
    Feature: pyboost function.
    Description: test function roll_ext backward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 3
    dims = 1
    grad = generate_random_input((2, 3, 4), np.float32)

    expect_dout = generate_expect_backward_output(shifts, dims, grad)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        dout = roll_backward_func(Tensor(x), shifts, dims, Tensor(grad))
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op = ms.jit(roll_backward_func, jit_config=ms.JitConfig(jit_level="O0"))
        dout = op(Tensor(x), shifts, dims, Tensor(grad))
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        dout = roll_backward_func(Tensor(x), shifts, dims, Tensor(grad))

    np.testing.assert_allclose(dout[0].asnumpy(), expect_dout, rtol=1e-3)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_roll_ext_backward2(mode):
    """
    Feature: pyboost function.
    Description: test function roll_ext backward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 3
    dims = None
    grad = generate_random_input((2, 3, 4), np.float32)

    expect_dout = generate_expect_backward_output(shifts, dims, grad)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        dout = roll_backward_func(Tensor(x), shifts, dims, Tensor(grad))
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE)
        op = ms.jit(roll_backward_func, jit_config=ms.JitConfig(jit_level="O0"))
        dout = op(Tensor(x), shifts, dims, Tensor(grad))
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)
        dout = roll_backward_func(Tensor(x), shifts, dims, Tensor(grad))

    np.testing.assert_allclose(dout[0].asnumpy(), expect_dout, rtol=1e-3)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.PYNATIVE_MODE])
def test_ops_roll_ext_dynamic_shape(context_mode):
    """
    Feature: pyboost function.
    Description: test function roll_ext forward with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x1 = Tensor(generate_random_input((2, 3, 4), np.float32))
    shifts1 = 3
    dims1 = None

    x2 = Tensor(generate_random_input((2, 3, 4), np.float32))
    shifts2 = (2, 3)
    dims2 = (1, 2)

    x3 = Tensor(generate_random_input((2, 3, 4), np.float32))
    shifts3 = 3
    dims3 = 1

    test_cell = test_utils.to_cell_obj(roll_forward_func)
    TEST_OP(test_cell, [[x1, shifts1, dims1], [x2, shifts2, dims2]], grad=True, jit_level="O0")
    TEST_OP(test_cell, [[x2, shifts2, dims2], [x3, shifts3, dims3]], grad=True, jit_level="O0")