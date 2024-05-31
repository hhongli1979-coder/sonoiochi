# Copyright 2024 Huawei Technoelu_gradies Co., Ltd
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
from mindspore import context, Tensor, jit, JitConfig
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


elu_grad = ms.ops.auto_generate.EluGrad()

def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(dy, y_x, alpha, dtype):
    return (dy * np.where(y_x > 0, 1, y_x*1 + 1 * alpha * 1)).astype(dtype)



@test_utils.run_with_cell
def elu_grad_forward_func(dy, y, alpha):
    return elu_grad(dy, y, alpha)

@test_utils.run_with_cell
def elu_grad_vmap_func(dy, y, alpha):
    return ms.ops.vmap(elu_grad_forward_func, in_axes=(0, 0, None), out_axes=0)(dy, y, alpha)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
def test_elu_grad_forward(mode):
    """
    Feature: test elu_grad operator
    Description: test elu_grad run by pyboost
    Expectation: success
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    y_np = generate_random_input((2, 3, 4), np.float32)
    dy_np = generate_random_input((2, 3, 4), np.float32)
    y_tensor = Tensor(y_np, ms.float32)
    dy_tensor = Tensor(dy_np, ms.float32)
    output = elu_grad_forward_func(dy_tensor, y_tensor, alpha)
    expect = generate_expect_forward_output(dy_np, y_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.parametrize('jit_level', ["O0"])
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
def test_elu_grad_dynamic_shape_testop(jit_level):
    """
    Feature: Test elu_grad with dynamic shape in graph mode using TEST_OP.
    Description: call ops.elu_grad with valid input and index.
    Expectation: return the correct value.
    """

    alpha1 = np.random.uniform(0.5, 2)
    alpha2 = np.random.uniform(0.5, 2)
    y1 = generate_random_input((3, 4, 5), np.float32)
    dy1 = generate_random_input((3, 4, 5), np.float32)
    y2 = generate_random_input((3, 7, 8, 3), np.float32)
    dy2 = generate_random_input((3, 7, 8, 3), np.float32)

    TEST_OP(elu_grad_forward_func, [[ms.Tensor(dy1), ms.Tensor(y1), alpha1],
                                    [ms.Tensor(dy2), ms.Tensor(y2), alpha2]], grad=False, jit_level=jit_level)


# ms.GRAPH_MODE not supported
@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
def test_elu_grad_vmap(mode):
    """
    Feature: pyboost function.
    Description: test function elu_grad vmap feature.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    y_np = generate_random_input((2, 3, 4), np.float32)
    dy_np = generate_random_input((2, 3, 4), np.float32)
    y_tensor = Tensor(y_np, ms.float32)
    dy_tensor = Tensor(dy_np, ms.float32)
    output = elu_grad_vmap_func(dy_tensor, y_tensor, alpha)
    expect = generate_expect_forward_output(dy_np, y_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


# GE not supported
@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_grad_forward_static_shape(mode):
    """
    Feature: Test elu_grad with static shape in graph and pynative mode.
    Description: call ops.elu with valid input and index.
    Expectation: return the correct value.
    """

    alpha = np.random.uniform(0.5, 2)
    y_np = generate_random_input((2, 3, 4), np.float32)
    dy_np = generate_random_input((2, 3, 4), np.float32)
    y_tensor = Tensor(y_np, ms.float32)
    dy_tensor = Tensor(dy_np, ms.float32)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = elu_grad_forward_func(dy_tensor, y_tensor, alpha)
    elif mode == 'KBK':
        context.set_context(mode=ms.GRAPH_MODE)
        output = (jit(elu_grad_forward_func, jit_config=JitConfig(jit_level="O0")))(dy_tensor, y_tensor, alpha)
    else:
        context.set_context(mode=ms.GRAPH_MODE)
        output = (jit(elu_grad_forward_func, jit_config=JitConfig(jit_level="O2")))(dy_tensor, y_tensor, alpha)

    expect = generate_expect_forward_output(dy_np, y_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


# ms.GRAPH_MODE not supported
@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
def test_elu_grad_forward_bfloat16(mode):
    """
    Feature: Test elu_grad operator
    Description: Test elu_grad run by pyboost
    Expectation: success
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    dy_tensor = Tensor(generate_random_input((2, 3, 4), np.float32), ms.bfloat16)
    dy_np = dy_tensor.float().asnumpy()
    y_tensor = Tensor(generate_random_input((2, 3, 4), np.float32), ms.bfloat16)
    y_np = y_tensor.float().asnumpy()
    output = elu_grad_forward_func(dy_tensor, y_tensor, alpha)
    expect = generate_expect_forward_output(dy_np, y_np, alpha, np.float32)
    np.testing.assert_allclose(output.float().asnumpy(), expect, rtol=4e-3, atol=4e-3)


# ms.GRAPH_MODE not supported
@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
def test_elu_grad_forward_float16(mode):
    """
    Feature: Test elu_grad operator
    Description: Test elu_grad run by pyboost
    Expectation: success
    """
    context.set_context(mode=mode)

    alpha = np.random.uniform(0.5, 2)
    y_np = generate_random_input((2, 3, 4), np.float16)
    dy_np = generate_random_input((2, 3, 4), np.float16)
    y_tensor = Tensor(y_np, ms.float16)
    dy_tensor = Tensor(dy_np, ms.float16)
    output = elu_grad_forward_func(dy_tensor, y_tensor, alpha)
    expect = generate_expect_forward_output(dy_np, y_np, alpha, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3, atol=1e-3)
