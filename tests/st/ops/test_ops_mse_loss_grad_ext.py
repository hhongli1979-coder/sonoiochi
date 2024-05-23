# Copyright 2024 Huawei Technomse_loss_grad_exties Co., Ltd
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


context.set_context(device_id=7)

mse_loss_grad_ext = ms.ops.auto_generate.MSELossGradExt()


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

def generate_random_number():
    return np.random.randn()
def generate_random_loss_number():
    return np.random.uniform(0, 1000)




def generate_expect_forward_output(dout_np, input_np, target_np, reduction, dtype):
    cof = 2.
    if reduction == 'mean':
        cof = cof/(input_np - target_np).size
    return (dout_np * (input_np - target_np) * cof).astype(dtype)



@test_utils.run_with_cell
def mse_loss_grad_ext_forward_func(dout, out, target, reduction):
    return mse_loss_grad_ext(dout, out, target, reduction)


# @test_utils.run_with_cell
# def mse_loss_grad_ext_vmap_func(dout, out, target, reduction):
#     return ms.ops.vmap(mse_loss_grad_ext_forward_func, in_axes=(0, 0, 0, None), out_axes=0)(dout, out, target, reduction)



context.set_context(device_id=4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', ['KBK', 'pynative'])
@pytest.mark.parametrize("reduction", ["mean"])
def test_mse_loss_grad_ext_forward(mode, reduction):
    """
    Feature: test mse_loss_grad_ext operator
    Description: test mse_loss_grad_ext run by pyboost
    Expectation: success
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_config={"jit_level": "O0"})

    
    input_np = generate_random_input((1, 3, 2), np.float32)
    input_tensor = Tensor(input_np, ms.float32)

    
    target_np = generate_random_input((4, 3, 1), np.float32)
    target_tensor = Tensor(target_np, ms.float32)


    if reduction == "none":
        dout_np = generate_random_input((4, 3, 2), np.float32)
        dout_tensor = Tensor(dout_np, ms.float32)
    else:
        dout_np = np.random.random()
        dout_tensor = Tensor(dout_np, ms.float32)
    
    
    output = mse_loss_grad_ext_forward_func(dout_tensor, input_tensor, target_tensor, reduction)
    expect = generate_expect_forward_output(dout_np, input_np, target_np, reduction, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)






@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', ['KBK', 'pynative'])
@pytest.mark.parametrize("reduction", ["mean"])
def test_mse_loss_grad_ext_forward_2(mode, reduction):
    """
    Feature: test mse_loss_grad_ext operator
    Description: test mse_loss_grad_ext run by pyboost
    Expectation: success
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_config={"jit_level": "O0"})

    
    input_np = generate_random_input((4, 3, 2), np.float32)
    input_tensor = Tensor(input_np, ms.float32)

    
    target_np = generate_random_input((1, 3, 1), np.float32)
    target_tensor = Tensor(target_np, ms.float32)


    if reduction == "none":
        dout_np = generate_random_input((4, 3, 2), np.float32)
        dout_tensor = Tensor(dout_np, ms.float32)
    else:
        dout_np = np.random.random()
        dout_tensor = Tensor(dout_np, ms.float32)
    
    
    output = mse_loss_grad_ext_forward_func(dout_tensor, input_tensor, target_tensor, reduction)
    expect = generate_expect_forward_output(dout_np, input_np, target_np, reduction, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)






@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', ['KBK', 'pynative'])
@pytest.mark.parametrize("reduction", ["mean"])
def test_mse_loss_grad_ext_forward_3(mode, reduction):
    """
    Feature: test mse_loss_grad_ext operator
    Description: test mse_loss_grad_ext run by pyboost
    Expectation: success
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_config={"jit_level": "O0"})

    
    input_np = generate_random_input((1, 3, 1), np.float32)
    input_tensor = Tensor(input_np, ms.float32)

    
    target_np = generate_random_input((4, 3, 2), np.float32)
    target_tensor = Tensor(target_np, ms.float32)


    if reduction == "none":
        dout_np = generate_random_input((4, 3, 2), np.float32)
        dout_tensor = Tensor(dout_np, ms.float32)
    else:
        dout_np = np.random.random()
        dout_tensor = Tensor(dout_np, ms.float32)
    
    
    output = mse_loss_grad_ext_forward_func(dout_tensor, input_tensor, target_tensor, reduction)
    expect = generate_expect_forward_output(dout_np, input_np, target_np, reduction, np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)




# # ms.GRAPH_MODE not supported
# @pytest.mark.level1
# @pytest.mark.env_onecard
# @pytest.mark.platform_x86_cpu
# @pytest.mark.platform_x86_gpu_training
# @pytest.mark.platform_arm_ascend_training
# @pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
# @pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
# def test_mse_loss_grad_ext_vmap(mode, reduction):
#     """
#     Feature: pyboost function.
#     Description: test function mse_loss_grad_ext vmap feature.
#     Expectation: expect correct result.
#     """
#     context.set_context(mode=mode)


#     x_np = generate_random_input((2, 3, 4, 5), np.float32)
#     x_tensor = Tensor(x_np, ms.float32)
#     target_np = generate_random_input((2, 3, 4), np.float32)
#     target_tensor = Tensor(target_np, ms.float32)

#     output = mse_loss_grad_ext_vmap_func(x_tensor, target_tensor, reduction)
#     expect = generate_expect_forward_output(x_np, target_np, reduction, np.float32)
#     np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)



@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_mse_loss_grad_dynamic_shape_testop(reduction):
    """
    Feature: Test mse_loss with dynamic shape in graph mode using TEST_OP.
    Description: call ops.mse_loss with valid input and index.
    Expectation: return the correct value.
    """

    x1 = generate_random_input((6, 2), np.float32)
    target1 = generate_random_input((2, 6, 1), np.float32)
    
    reduction1 = reduction

    x2 = generate_random_input((3, 1, 2), np.float32)
    target2 = generate_random_input((5, 3, 4, 1), np.float32)
    
    reduction2 = reduction

    if reduction == "none":
        dout1 = generate_random_input((2, 6, 2), np.float32)
        dout2 = generate_random_input((5, 3, 4 ,2), np.float32)
    else:
        dout1 = np.random.random()
        dout2 = np.random.random()


    TEST_OP(mse_loss_grad_ext, [[ms.Tensor(dout1), ms.Tensor(x1), ms.Tensor(target1), reduction1], 
                                   [ms.Tensor(dout2), ms.Tensor(x2), ms.Tensor(target2), reduction2
                                ]], 'mse_loss_grad_ext', disable_mode=['GRAPH_MODE'], disable_grad=True, disable_input_check=True)
