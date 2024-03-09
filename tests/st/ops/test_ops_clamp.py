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
from mindspore.ops import clamp
import mindspore.common.dtype as mstype
import mindspore as ms
import tests.st.utils.test_utils as test_utils


def generate_random_input(shape, dtype):
    return np.random.randint(1, 10, size=shape).astype(dtype)

def generate_expect_forward_output(x, min, max):
    return np.clip(x, min, max)

def generate_expect_backward_output(x, min, max):
    out = np.ones_like(x)
    if min is not None:
        out = np.select([x >= min], [out], 0)
    if max is not None:
        out = np.select([x <= max], [out], 0)
    return out


@test_utils.run_with_cell
def clamp_forward_func(x, min, max):
    return clamp(x, min, max)


@test_utils.run_with_cell
def clamp_backward_func(x, min, max):
    return ops.grad(clamp_forward_func, (0, 1, 2))(x, min, max)


# @test_utils.run_with_cell
# def clamp_vmap_func(x, dtype):
#     return ops.vmap(clamp_forward_func, in_axes=(0, None), out_axes=0)(x, dtype)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_forward0(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4, 5), np.float32)
    # min & max
    output = clamp_forward_func(ms.Tensor(x), 2, 7)
    expect = generate_expect_forward_output(x, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4, 5)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_forward1(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4, 5), np.float32)
    # min
    output = clamp_forward_func(ms.Tensor(x), 2, None)
    expect = generate_expect_forward_output(x, 2, None)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4, 5)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_forward2(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4, 5), np.float32)
    # max
    output = clamp_forward_func(ms.Tensor(x), None, 7)
    expect = generate_expect_forward_output(x, None, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4, 5)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_backward0(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4), np.float32)
    # min & max
    output = clamp_backward_func(ms.Tensor(x), 2, 7)
    expect = generate_expect_backward_output(x, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_backward1(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4), np.float32)
    # min
    output = clamp_backward_func(ms.Tensor(x), 2, None)
    expect = generate_expect_backward_output(x, 2, None)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_backward2(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4), np.float32)
    # max
    output = clamp_backward_func(ms.Tensor(x), None, 7)
    expect = generate_expect_backward_output(x, None, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4)


# @pytest.mark.level1
# @pytest.mark.env_onecard
# @pytest.mark.platform_x86_cpu
# @pytest.mark.platform_x86_gpu_training
# @pytest.mark.platform_arm_ascend_training
# @pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
# def test_ops_cast_vmap(context_mode):
#     """
#     Feature: pyboost function.
#     Description: test function cast vmap feature.
#     Expectation: expect correct result.
#     """
#     ms.context.set_context(mode=context_mode)
#     x = generate_random_input((2, 3, 4, 5), np.float32)
#     dtype = mstype.float16
#     output = cast_vmap_func(ms.Tensor(x), dtype)
#     assert output.asnumpy().dtype == 'float16'
#     assert output.asnumpy().shape == (2, 3, 4, 5)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_forward_dynamic_shape(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp forward with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None, None, None], dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(clamp_forward_func)
    test_cell.set_inputs(x_dyn, 2, 7)
    x1 = generate_random_input((2, 3, 4, 5), np.float32)
    output = test_cell(ms.Tensor(x1), 2, 7)
    expect = generate_expect_forward_output(x1, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4, 5)
    x2 = generate_random_input((3, 4, 5, 6), np.float32)
    output = test_cell(ms.Tensor(x2), 2, 7)
    expect = generate_expect_forward_output(x2, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (3, 4, 5, 6)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_forward_dynamic_rank(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp forward with dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(clamp_forward_func)
    test_cell.set_inputs(x_dyn, 2, 7)
    x1 = generate_random_input((2, 3, 4, 5), np.float32)
    output = test_cell(ms.Tensor(x1), 2, 7)
    expect = generate_expect_forward_output(x1, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4, 5)
    x2 = generate_random_input((3, 4, 5, 6), np.float32)
    output = test_cell(ms.Tensor(x2), 2, 7)
    expect = generate_expect_forward_output(x2, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (3, 4, 5, 6)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_backward_dynamic_shape(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp backward with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None, None, None], dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(clamp_backward_func)
    test_cell.set_inputs(x_dyn, 2, 7)
    x1 = generate_random_input((2, 3, 4, 5), np.float32)
    output = test_cell(ms.Tensor(x1), 2, 7)
    expect = generate_expect_backward_output(x1, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4, 5)
    x2 = generate_random_input((3, 4, 5, 6), np.float32)
    output = test_cell(ms.Tensor(x2), 2, 7)
    expect = generate_expect_backward_output(x2, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (3, 4, 5, 6)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_clamp_backward_dynamic_rank(context_mode):
    """
    Feature: pyboost function.
    Description: test function clamp backward with dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(clamp_backward_func)
    test_cell.set_inputs(x_dyn, 2, 7)
    x1 = generate_random_input((2, 3, 4, 5), np.float32)
    output = test_cell(ms.Tensor(x1), 2, 7)
    expect = generate_expect_backward_output(x1, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (2, 3, 4, 5)
    x2 = generate_random_input((3, 4, 5, 6), np.float32)
    output = test_cell(ms.Tensor(x2), 2, 7)
    expect = generate_expect_backward_output(x2, 2, 7)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (3, 4, 5, 6)
