# Copyright 2024 Huawei Technoeluies Co., Ltd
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
from mindspore import mint, context, Tensor, jit, JitConfig
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

def generate_expect_forward_output(x, alpha, dtype):
    return np.where(x > 0, x * 1, alpha * 1 * (np.exp(x * 1) - 1)).astype(dtype)

def generate_expect_backward_output(x, alpha, dtype):
    return  np.where(x > 0, 1, alpha * 1 * 1 * np.exp(x * 1)).astype(dtype)


@test_utils.run_with_cell
def elu_forward_func(x, alpha):
    return mint.nn.functional.elu(x, alpha)

@test_utils.run_with_cell
def elu_backward_func(x, alpha):
    return ms.ops.grad(elu_forward_func, (0))(x, alpha)

@test_utils.run_with_cell
def elu_vmap_func(x, alpha):
    return ms.ops.vmap(elu_forward_func, in_axes=(0, None), out_axes=0)(x, alpha)



#ms.GRAPH_MODE not supported
@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dtype_tol", [[np.float32, ms.float32, 1e-4], [np.float16, ms.float16, 1e-3]])
def test_elu_forward_ascend(mode, dtype_tol):
    """
    Feature: test elu operator
    Description: test elu run by pyboost
    Expectation: success
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_np = generate_random_input((2, 3, 4), dtype_tol[0])
    x_tensor = Tensor(x_np, dtype_tol[1])
    output = elu_forward_func(x_tensor, alpha)
    expect = generate_expect_forward_output(x_np, alpha, dtype_tol[0])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=dtype_tol[2], atol=dtype_tol[2])


#ms.GRAPH_MODE not supported
@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dtype_tol", [[np.float32, ms.float32, 1e-4], [np.float16, ms.float16, 1e-3]])
def test_elu_backward_ascend(mode, dtype_tol):
    """
    Feature: test elu operator
    Description: test elu run by pyboost
    Expectation: success
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_np = generate_random_input((2, 3, 4), dtype_tol[0])
    x_tensor = Tensor(x_np, dtype_tol[1])
    output = elu_backward_func(x_tensor, alpha)
    expect = generate_expect_backward_output(x_np, alpha, dtype_tol[0])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=dtype_tol[2], atol=dtype_tol[2])



@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("dtype_tol", [[np.float32, ms.float32, 1e-4]])
def test_elu_forward_GE(dtype_tol):
    """
    Feature: test elu operator
    Description: test elu run by pyboost
    Expectation: success
    """
    context.set_context(mode=ms.GRAPH_MODE)

    # Only support alpha = 1.0 in GE mode
    alpha = 1.0
    x_np = generate_random_input((2, 3, 4), dtype_tol[0])
    x_tensor = Tensor(x_np, dtype_tol[1])
    output = elu_forward_func(x_tensor, alpha)
    expect = generate_expect_forward_output(x_np, alpha, dtype_tol[0])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=dtype_tol[2], atol=dtype_tol[2])


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("dtype_tol", [[np.float32, ms.float32, 1e-4]])
def test_elu_backward_GE(dtype_tol):
    """
    Feature: test elu operator
    Description: test elu run by pyboost
    Expectation: success
    """
    context.set_context(mode=ms.GRAPH_MODE)

    # Only support alpha = 1.0 in GE mode
    alpha = 1.0
    x_np = generate_random_input((2, 3, 4), dtype_tol[0])
    x_tensor = Tensor(x_np, dtype_tol[1])
    output = elu_backward_func(x_tensor, alpha)
    expect = generate_expect_backward_output(x_np, alpha, dtype_tol[0])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=dtype_tol[2], atol=dtype_tol[2])


#ms.GRAPH_MODE not supported
@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
def test_elu_vmap(mode):
    """
    Feature: pyboost function.
    Description: test function elu vmap feature.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_np = generate_random_input((2, 3, 4, 5), np.float32)
    x_tensor = Tensor(x_np, ms.float32)
    output = elu_vmap_func(x_tensor, alpha)
    expect = generate_expect_forward_output(x_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_elu_forward_dynamic_shape(mode):
    """
    Feature: pyboost function.
    Description: test function elu forward with dynamic shape.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_dyn = Tensor(shape=[None, None, None, None], dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(elu_forward_func)
    test_cell.set_inputs(x_dyn, alpha)

    x1_np = generate_random_input((2, 3, 4, 5), np.float32)
    x1_tensor = Tensor(x1_np, ms.float32)
    output = test_cell(x1_tensor, alpha)
    expect = generate_expect_forward_output(x1_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x2_np = generate_random_input((3, 4, 5, 6), np.float32)
    x2_tensor = Tensor(x2_np, ms.float32)
    output = test_cell(x2_tensor, alpha)
    expect = generate_expect_forward_output(x2_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_elu_forward_dynamic_rank(mode):
    """
    Feature: pyboost function.
    Description: test function elu forward with dynamic rank.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_dyn = Tensor(shape=None, dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(elu_forward_func)
    test_cell.set_inputs(x_dyn, alpha)

    x1_np = generate_random_input((2, 3, 4, 5), np.float32)
    x1_tensor = Tensor(x1_np, ms.float32)
    output = test_cell(x1_tensor, alpha)
    expect = generate_expect_forward_output(x1_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x2_np = generate_random_input((3, 4, 5, 6), np.float32)
    x2_tensor = Tensor(x2_np, ms.float32)
    output = test_cell(x2_tensor, alpha)
    expect = generate_expect_forward_output(x2_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)



@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_elu_backward_dynamic_shape(mode):
    """
    Feature: pyboost function.
    Description: test function elu backward with dynamic shape.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_dyn = Tensor(shape=[None, None, None, None], dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(elu_backward_func)
    test_cell.set_inputs(x_dyn, alpha)

    x1_np = generate_random_input((2, 3, 4, 5), np.float32)
    x1_tensor = Tensor(x1_np, ms.float32)
    output = test_cell(x1_tensor, alpha)
    expect = generate_expect_backward_output(x1_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x2_np = generate_random_input((3, 4, 5, 6), np.float32)
    x2_tensor = Tensor(x2_np, ms.float32)
    output = test_cell(x2_tensor, alpha)
    expect = generate_expect_backward_output(x2_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_elu_backward_dynamic_rank(mode):
    """
    Feature: pyboost function.
    Description: test function elu backward with dynamic rank.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_dyn = Tensor(shape=None, dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(elu_backward_func)
    test_cell.set_inputs(x_dyn, alpha)

    x1_np = generate_random_input((2, 3, 4, 5), np.float32)
    x1_tensor = Tensor(x1_np, ms.float32)
    output = test_cell(x1_tensor, alpha)
    expect = generate_expect_backward_output(x1_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x2_np = generate_random_input((3, 4, 5, 6), np.float32)
    x2_tensor = Tensor(x2_np, ms.float32)
    output = test_cell(x2_tensor, alpha)
    expect = generate_expect_backward_output(x2_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.parametrize('jit_level', ["O0", "O2"])
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
def test_elu_dynamic_shape_testop(jit_level):
    """
    Feature: Test elu with dynamic shape in graph mode using TEST_OP.
    Description: call ops.elu with valid input and index.
    Expectation: return the correct value.
    """

    alpha1 = np.random.uniform(0.5, 2)
    alpha2 = np.random.uniform(0.5, 2)
    x1 = generate_random_input((3, 4, 5), np.float32)
    x2 = generate_random_input((3, 7, 8, 3), np.float32)
    TEST_OP(elu_forward_func, [[ms.Tensor(x1), alpha1], [ms.Tensor(x2), alpha2]], grad=True, jit_level=jit_level)


# GE not supported
@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_forward_static_shape(mode):
    """
    Feature: Test elu with static shape in graph and pynative mode.
    Description: call ops.elu with valid input and index.
    Expectation: return the correct value.
    """

    alpha = np.random.uniform(0.5, 2)
    x_np = generate_random_input((3, 4, 5), np.float32)
    x_tensor = Tensor(x_np, ms.float32)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = elu_forward_func(x_tensor, alpha)
    elif mode == 'KBK':
        context.set_context(mode=ms.GRAPH_MODE)
        output = (jit(elu_forward_func, jit_config=JitConfig(jit_level="O0")))(x_tensor, alpha)
    else:
        context.set_context(mode=ms.GRAPH_MODE)
        output = (jit(elu_forward_func, jit_config=JitConfig(jit_level="O2")))(x_tensor, alpha)

    expect = generate_expect_forward_output(x_np, alpha, np.float32)
    assert np.allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


# GE not supported
@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_backward_static_shape(mode):
    """
    Feature: Test elu with static shape in graph and pynative mode.
    Description: call ops.elu with valid input and index.
    Expectation: return the correct value.
    """

    alpha = np.random.uniform(0.5, 2)
    x_np = generate_random_input((3, 4, 5), np.float32)
    x_tensor = Tensor(x_np, ms.float32)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = elu_backward_func(x_tensor, alpha)
    elif mode == 'KBK':
        context.set_context(mode=ms.GRAPH_MODE)
        output = (jit(elu_backward_func, jit_config=JitConfig(jit_level="O0")))(x_tensor, alpha)
    else:
        context.set_context(mode=ms.GRAPH_MODE)
        output = (jit(elu_backward_func, jit_config=JitConfig(jit_level="O2")))(x_tensor, alpha)

    expect = generate_expect_backward_output(x_np, alpha, np.float32)
    assert np.allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


#ms.GRAPH_MODE not supported
@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
def test_elu_forward_bfloat16(mode):
    """
    Feature: test elu operator
    Description: test elu run by ascend
    Expectation: success
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_tensor = Tensor(generate_random_input((2, 3, 4), np.float32), ms.bfloat16)
    x_np = x_tensor.float().asnumpy()
    output = elu_forward_func(x_tensor, alpha)
    expect = generate_expect_forward_output(x_np, alpha, np.float32)
    np.testing.assert_allclose(output.float().asnumpy(), expect, rtol=4e-3, atol=4e-3)



#ms.GRAPH_MODE not supported
@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
def test_elu_backward_bfloat16(mode):
    """
    Feature: test elu operator
    Description: test elu run by ascend
    Expectation: success
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_tensor = Tensor(generate_random_input((2, 3, 4), np.float32), ms.bfloat16)
    x_np = x_tensor.float().asnumpy()
    output = elu_backward_func(x_tensor, alpha)
    expect = generate_expect_backward_output(x_np, alpha, np.float32)
    np.testing.assert_allclose(output.float().asnumpy(), expect, rtol=4e-3, atol=4e-3)



#ms.GRAPH_MODE not supported
@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dtype_tol", [[np.float32, ms.float32, 1e-4], [np.float64, ms.float64, 1e-4]])
def test_elu_forward_cpu(mode, dtype_tol):
    """
    Feature: test elu operator
    Description: test elu run by CPU
    Expectation: success
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_np = generate_random_input((2, 3, 4), dtype_tol[0])
    x_tensor = Tensor(x_np, dtype_tol[1])
    output = elu_forward_func(x_tensor, alpha)
    expect = generate_expect_forward_output(x_np, alpha, dtype_tol[0])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=dtype_tol[2], atol=dtype_tol[2])


#ms.GRAPH_MODE not supported
@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dtype_tol", [[np.float32, ms.float32, 1e-4], [np.float64, ms.float64, 1e-4]])
def test_elu_backward_cpu(mode, dtype_tol):
    """
    Feature: test elu operator
    Description: test elu run by CPU
    Expectation: success
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    x_np = generate_random_input((2, 3, 4), dtype_tol[0])
    x_tensor = Tensor(x_np, dtype_tol[1])
    output = elu_backward_func(x_tensor, alpha)
    expect = generate_expect_backward_output(x_np, alpha, dtype_tol[0])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=dtype_tol[2], atol=dtype_tol[2])


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dtype_tol", [[np.float32, ms.float32, 1e-4]])
def test_elu_forward_GPU(mode, dtype_tol):
    """
    Feature: test elu operator
    Description: test elu run by GPU
    Expectation: success
    """
    context.set_context(mode=mode)

    # Only support alpha = 1.0 for GPU
    alpha = 1.0
    x_np = generate_random_input((2, 3, 4), dtype_tol[0])
    x_tensor = Tensor(x_np, dtype_tol[1])
    output = elu_forward_func(x_tensor, alpha)
    expect = generate_expect_forward_output(x_np, alpha, dtype_tol[0])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=dtype_tol[2], atol=dtype_tol[2])



@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dtype_tol", [[np.float32, ms.float32, 1e-4]])
def test_elu_backward_GPU(mode, dtype_tol):
    """
    Feature: test elu operator
    Description: test elu run by GPU
    Expectation: success
    """
    context.set_context(mode=mode)

    # Only support alpha = 1.0 for GPU
    alpha = 1.0
    x_np = generate_random_input((2, 3, 4), dtype_tol[0])
    x_tensor = Tensor(x_np, dtype_tol[1])
    output = elu_backward_func(x_tensor, alpha)
    expect = generate_expect_backward_output(x_np, alpha, dtype_tol[0])
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=dtype_tol[2], atol=dtype_tol[2])
