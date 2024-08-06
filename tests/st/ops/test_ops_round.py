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
from mindspore import ops, jit, JitConfig
from mindspore.ops import round
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP

def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

def generate_expect_forward_output(x):
    return np.round(x)

def generate_expect_forward_output_with_decimals(x, decimals):
    return np.round(x, decimals)

def generate_expect_backward_output(x):
    return np.zeros(x.shape).astype(np.float32)

@test_utils.run_with_cell
def round_forward_func(x):
    return round(x)

@test_utils.run_with_cell
def round_forward_func_with_decimals(x, decimals):
    return round(x, decimals)

@test_utils.run_with_cell
def round_backward_func(x):
    return ops.grad(round_forward_func, (0))(x)

@test_utils.run_with_cell
def round_vmap_func(x):
    return ops.vmap(round_forward_func)(x)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_round_normal_cpu_gpu(context_mode):
    ms.context.set_context(mode=context_mode)

    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = round_forward_func(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = round_backward_func(ms.Tensor(x))
    expect = generate_expect_backward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_round_normal_ascend_pynative_kbk(context_mode):
    """
    Feature: pyboost function.
    Description: test function round forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = round_forward_func(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = round_backward_func(ms.Tensor(x))
    expect = generate_expect_backward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    decimals = 2
    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = round_forward_func_with_decimals(ms.Tensor(x), decimals)
    expect = generate_expect_forward_output_with_decimals(x, decimals)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = round_forward_func_with_decimals(ms.Tensor(x), ms.Tensor(decimals))
    expect = generate_expect_forward_output_with_decimals(x, decimals)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    decimals = -2
    x = generate_random_input((2, 3, 4, 5), np.float32)
    x = x * 1000
    output = round_forward_func_with_decimals(ms.Tensor(x), decimals)
    expect = generate_expect_forward_output_with_decimals(x, decimals)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', ['GE'])
def test_ops_round_normal_ascend_GE(context_mode):
    """
    Feature: pyboost function.
    Description: test function round forward and backward.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = (jit(round_forward_func, jit_config=JitConfig(jit_level="O2")))(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = (jit(round_backward_func, jit_config=JitConfig(jit_level="O2")))(ms.Tensor(x))
    expect = generate_expect_backward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_round_vmap(context_mode):
    """
    Feature: pyboost function.
    Description: test function round vmap feature.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = round_vmap_func(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_round_dynamic_shape_cpu_gpu(context_mode):
    """
    Feature: pyboost function.
    Description: test function round with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x1 = generate_random_input((2, 3, 4, 5), np.float32)
    x2 = generate_random_input((6, 7, 8), np.float32)
    TEST_OP(round_forward_func, [[ms.Tensor(x1)], [ms.Tensor(x2)]], 'round', disable_yaml_check=True)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_round_dynamic_shape_ascend(context_mode):
    """
    Feature: pyboost function.
    Description: test function round with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x1 = generate_random_input((2, 3, 4, 5), np.float32)
    x2 = generate_random_input((6, 7, 8), np.float32)
    TEST_OP(round_forward_func, [[ms.Tensor(x1)], [ms.Tensor(x2)]], 'round', disable_yaml_check=True)

    x1 = generate_random_input((2, 3, 4, 5), np.float32)
    x2 = generate_random_input((6, 7, 8), np.float32)
    TEST_OP(round_forward_func_with_decimals, [[ms.Tensor(x1), 3], [ms.Tensor(x2), 2]], 'round')
