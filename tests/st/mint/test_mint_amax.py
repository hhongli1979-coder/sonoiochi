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
from mindspore import ops, mint, jit
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark

def generate_random_input(shape, dtype):
    return np.random.randint(1, 10, size=shape).astype(dtype)

def amax_forward_func(input_x, dim=(), keepdim=False):
    y = mint.amax(input_x, dim, keepdim)
    return y

def amax_backward_func(input_x, dim=(), keepdim=False):
    grad = ops.grad(amax_forward_func)(input_x, dim, keepdim)
    return grad

def generate_expect_forward_output(input_x, dim=(), keepdim=False):
    # Use numpy's amax for expected output
    if dim == ():
        # Reduce all dimensions
        result = np.amax(input_x)
        if keepdim:
            # Keep all dimensions as 1
            result = np.full(input_x.shape, result)
    else:
        result = np.amax(input_x, axis=dim, keepdims=keepdim)
    return result

def generate_expect_backward_output(input_x, dim=(), keepdim=False):
    # For gradient, we'll use ops.amax as reference
    grad = ops.grad(ops.amax)(input_x, dim, keepdim)
    return grad

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_amax_basic(mode, dtype):
    """
    Feature: mint.amax
    Description: test mint.amax basic functionality
    Expectation: expect correct shape result.
    """
    input_x = generate_random_input((2, 3, 4), dtype)
    dim = 1
    keepdim = False
    expect_forward = generate_expect_forward_output(input_x, dim, keepdim)
    expect_grad = generate_expect_backward_output(ms.Tensor(input_x), dim, keepdim)
    
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        res = amax_forward_func(ms.Tensor(input_x), dim, keepdim)
        res_grad = amax_backward_func(ms.Tensor(input_x), dim, keepdim)
    elif mode == 'KBK':
        res = (jit(amax_forward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
    else:
        res = (jit(amax_forward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
    
    np.testing.assert_allclose(res.asnumpy(), expect_forward, rtol=1e-5)
    np.testing.assert_allclose(res_grad.asnumpy(), expect_grad.asnumpy(), rtol=1e-5)

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_amax_all_dims(mode, dtype):
    """
    Feature: mint.amax
    Description: test mint.amax with dim=() (reduce all dimensions)
    Expectation: expect correct scalar result.
    """
    input_x = generate_random_input((2, 3, 4), dtype)
    dim = ()
    keepdim = False
    expect_forward = generate_expect_forward_output(input_x, dim, keepdim)
    expect_grad = generate_expect_backward_output(ms.Tensor(input_x), dim, keepdim)
    
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        res = amax_forward_func(ms.Tensor(input_x), dim, keepdim)
        res_grad = amax_backward_func(ms.Tensor(input_x), dim, keepdim)
    elif mode == 'KBK':
        res = (jit(amax_forward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
    else:
        res = (jit(amax_forward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
    
    np.testing.assert_allclose(res.asnumpy(), expect_forward, rtol=1e-5)
    np.testing.assert_allclose(res_grad.asnumpy(), expect_grad.asnumpy(), rtol=1e-5)

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_amax_keepdim(mode, dtype):
    """
    Feature: mint.amax
    Description: test mint.amax with keepdim=True
    Expectation: expect correct shape with kept dimensions.
    """
    input_x = generate_random_input((2, 3, 4), dtype)
    dim = 1
    keepdim = True
    expect_forward = generate_expect_forward_output(input_x, dim, keepdim)
    expect_grad = generate_expect_backward_output(ms.Tensor(input_x), dim, keepdim)
    
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        res = amax_forward_func(ms.Tensor(input_x), dim, keepdim)
        res_grad = amax_backward_func(ms.Tensor(input_x), dim, keepdim)
    elif mode == 'KBK':
        res = (jit(amax_forward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
    else:
        res = (jit(amax_forward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
    
    np.testing.assert_allclose(res.asnumpy(), expect_forward, rtol=1e-5)
    np.testing.assert_allclose(res_grad.asnumpy(), expect_grad.asnumpy(), rtol=1e-5)

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_amax_multiple_dims(mode, dtype):
    """
    Feature: mint.amax
    Description: test mint.amax with multiple dimensions
    Expectation: expect correct result when reducing multiple dimensions.
    """
    input_x = generate_random_input((2, 3, 4, 5), dtype)
    dim = (1, 2)
    keepdim = False
    expect_forward = generate_expect_forward_output(input_x, dim, keepdim)
    expect_grad = generate_expect_backward_output(ms.Tensor(input_x), dim, keepdim)
    
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        res = amax_forward_func(ms.Tensor(input_x), dim, keepdim)
        res_grad = amax_backward_func(ms.Tensor(input_x), dim, keepdim)
    elif mode == 'KBK':
        res = (jit(amax_forward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
    else:
        res = (jit(amax_forward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
    
    np.testing.assert_allclose(res.asnumpy(), expect_forward, rtol=1e-5)
    np.testing.assert_allclose(res_grad.asnumpy(), expect_grad.asnumpy(), rtol=1e-5)

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_amax_negative_dim(mode, dtype):
    """
    Feature: mint.amax
    Description: test mint.amax with negative dimension
    Expectation: expect correct result with negative dimension indexing.
    """
    input_x = generate_random_input((2, 3, 4), dtype)
    dim = -1  # Equivalent to dim = 2
    keepdim = False
    expect_forward = generate_expect_forward_output(input_x, dim, keepdim)
    expect_grad = generate_expect_backward_output(ms.Tensor(input_x), dim, keepdim)
    
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        res = amax_forward_func(ms.Tensor(input_x), dim, keepdim)
        res_grad = amax_backward_func(ms.Tensor(input_x), dim, keepdim)
    elif mode == 'KBK':
        res = (jit(amax_forward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(input_x), dim, keepdim)
    else:
        res = (jit(amax_forward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
        res_grad = (jit(amax_backward_func, backend="GE"))(ms.Tensor(input_x), dim, keepdim)
    
    np.testing.assert_allclose(res.asnumpy(), expect_forward, rtol=1e-5)
    np.testing.assert_allclose(res_grad.asnumpy(), expect_grad.asnumpy(), rtol=1e-5)

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_amax_dynamic_shape():
    """
    Feature: Test amax with dynamic shape in graph mode.
    Description: call mint.amax with valid input_x.
    Expectation: return the correct value.
    """
    input1 = ms.Tensor(generate_random_input((2, 3, 4), np.float32))
    input2 = ms.Tensor(generate_random_input((3, 4, 5), np.float32))

    TEST_OP(amax_forward_func, [[input1], [input2]], '', disable_input_check=True,
            disable_yaml_check=True, disable_mode=['GRAPH_MODE'], disable_resize=True)

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_amax_edge_cases():
    """
    Feature: Test amax edge cases
    Description: Test amax with edge cases like single element tensor
    Expectation: return the correct value.
    """
    # Test single element tensor
    input_single = ms.Tensor([5.0], ms.float32)
    res_single = amax_forward_func(input_single)
    assert res_single.asnumpy() == 5.0
    
    # Test 1D tensor
    input_1d = ms.Tensor([1, 2, 3, 4, 5], ms.float32)
    res_1d = amax_forward_func(input_1d, dim=0)
    assert res_1d.asnumpy() == 5.0
    
    # Test with all same values
    input_same = ms.Tensor([[3, 3, 3], [3, 3, 3]], ms.float32)
    res_same = amax_forward_func(input_same, dim=1)
    np.testing.assert_array_equal(res_same.asnumpy(), [3, 3]) 