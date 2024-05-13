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
from mindspore import ops
from mindspore.mint import hardsigmoid
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


@test_utils.run_with_cell
def hardsigmoid_forward_func(x):
    return hardsigmoid(x)


@test_utils.run_with_cell
def hardsigmoid_backward_func(x):
    return ops.grad(hardsigmoid_forward_func, (0))(x)


@test_utils.run_with_cell
def hardsigmoid_vmap_func(x):
    return ops.vmap(hardsigmoid_forward_func)(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_ops_hardsigmoid_forward(context_mode):
    """
    Feature: pyboost function.
    Description: test function hardsigmoid forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = np.array([-4.0, 1.0, 2.0, 3.0]).astype('float32')
    output = hardsigmoid_forward_func(ms.Tensor(x))
    expect = np.array([0., 0.6666667, 0.8333333, 1.]).astype('float32')
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_ops_hardsigmoid_bf16(context_mode):
    """
    Feature: pyboost function.
    Description: test function hardsigmoid forward(bf16).
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    input_tensor = ms.Tensor([0.5, 0.4, -0.3, -0.2], dtype=ms.bfloat16)
    output = hardsigmoid_forward_func(input_tensor)
    expect = np.array([0.5820, 0.5664, 0.4492, 0.4668])
    np.testing.assert_allclose(output.float().asnumpy(), expect, rtol=4e-3, atol=4e-3)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_ops_hardsigmoid_backward(context_mode):
    """
    Feature: pyboost function.
    Description: test function hardsigmoid backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = np.array([-4.0, 1.0, 2.0, 3.0]).astype('float32')
    output = hardsigmoid_backward_func(ms.Tensor(x))
    expect = np.array([0., 0.16666667, 0.16666667, 0.]).astype('float32')
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_ops_hardsigmoid_vmap(context_mode):
    """
    Feature: pyboost function.
    Description: test function hardsigmoid vmap feature.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = np.array([[0.5, 0.4, -0.3, -0.2]]).astype('float32')
    output = hardsigmoid_vmap_func(ms.Tensor(x))
    expect = np.array(
        [[0.5833333, 0.56666666, 0.45000002, 0.46666667]]).astype(np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_hardsigmoid_dynamic_shape(context_mode):
    """
    Feature: Test dynamic shape.
    Description: test function hardsigmoid  dynamic feature.
    Expectation: expect correct result.
    """
    ms_data1 = generate_random_input((2, 3, 4, 5), np.float32)
    ms_data2 = generate_random_input((3, 4, 5, 6), np.float32)
    TEST_OP(hardsigmoid_forward_func
            , [[ms.Tensor(ms_data1)], [ms.Tensor(ms_data2)]]
            , grad=True, mode=context_mode)
