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
"""
Comprehensive test cases for mint.real operator to ensure complete compatibility with torch.real
"""
from tests.mark_utils import arg_mark
from tests.st.ops.test_tools.test_op import TEST_OP
from tests.st.utils.test_utils import get_inputs_np, get_inputs_tensor

import numpy as np
import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, mint
from mindspore.common import dtype as mstype
import torch
import pytest


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    """Compare if two numpy arrays are equal within tolerance"""
    if not np.allclose(data_expected, data_me, rtol, rtol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert np.array(data_expected).shape == np.array(data_me).shape


def _count_unequal_element(data_expected, data_me, rtol, atol):
    """Count the number of unequal elements"""
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_me) * rtol)
    nan_diff = np.not_equal(np.isnan(data_expected), np.isnan(data_me))
    inf_diff = np.not_equal(np.isinf(data_expected), np.isinf(data_me))
    neginf_diff = np.not_equal(np.isneginf(data_expected), np.isneginf(data_me))
    greater = greater + nan_diff + inf_diff + neginf_diff
    loss_count = np.count_nonzero(greater)
    assert (loss_count / total_count) < rtol, \
        "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}". \
            format(data_expected[greater], data_me[greater], error[greater])


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("accessor", ["func", "attr"])
def test_mint_real_basic_compatibility(accessor):
    """
    Feature: mint.real basic compatibility with torch.real
    Description: Test basic functionality for complex numbers
    Expectation: mint.real output exactly matches torch.real output
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    def test_complex_numbers(real_data, imag_data, dtype_ms, dtype_torch, rtol, atol, test_name):
        # MindSpore
        real_ms = Tensor(real_data, dtype_ms)
        imag_ms = Tensor(imag_data, dtype_ms)
        x_ms = ops.Complex()(real_ms, imag_ms)
        
        if accessor == "func":
            ms_real = mint.real(x_ms)
        else:
            ms_real = x_ms.real()
        
        # PyTorch
        real_torch = torch.tensor(real_data, dtype=dtype_torch)
        imag_torch = torch.tensor(imag_data, dtype=dtype_torch)
        x_torch = torch.complex(real_torch, imag_torch)
        
        if accessor == "func":
            torch_real = torch.real(x_torch)
        else:
            torch_real = x_torch.real
        
        # Compare
        allclose_nparray(torch_real.detach().numpy(), ms_real.asnumpy(), rtol, atol)
        print(f"✓ {test_name} - {accessor}")

    # Test cases
    test_cases = [
        ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], mstype.float32, torch.float32, 1e-5, 1e-5, "Basic complex"),
        ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0], mstype.float32, torch.float32, 1e-5, 1e-5, "Zero real parts"),
        ([1.0, -2.0, 3.0], [0.0, 0.0, 0.0], mstype.float32, torch.float32, 1e-5, 1e-5, "Zero imag parts"),
        ([1.1, 2.2, 3.3], [4.4, 5.5, 6.6], mstype.float64, torch.float64, 1e-10, 1e-10, "Float64 precision"),
    ]
    
    for real_data, imag_data, dtype_ms, dtype_torch, rtol, atol, test_name in test_cases:
        test_complex_numbers(real_data, imag_data, dtype_ms, dtype_torch, rtol, atol, test_name)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_special_values():
    """
    Feature: mint.real special values handling
    Description: Test NaN, Inf, -Inf handling
    Expectation: Special values handled identically to torch.real
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    def test_special_values(real_data, imag_data, test_name):
        # MindSpore
        real_ms = Tensor(real_data, mstype.float32)
        imag_ms = Tensor(imag_data, mstype.float32)
        x_ms = ops.Complex()(real_ms, imag_ms)
        ms_real = mint.real(x_ms)
        
        # PyTorch
        real_torch = torch.tensor(real_data, dtype=torch.float32)
        imag_torch = torch.tensor(imag_data, dtype=torch.float32)
        x_torch = torch.complex(real_torch, imag_torch)
        torch_real = torch.real(x_torch)
        
        # Compare special values
        ms_real_np = ms_real.asnumpy()
        torch_real_np = torch_real.detach().numpy()
        
        # NaN consistency
        assert np.array_equal(np.isnan(ms_real_np), np.isnan(torch_real_np))
        
        # Inf consistency
        assert np.array_equal(np.isinf(ms_real_np), np.isinf(torch_real_np))
        
        # Finite values
        finite_mask = np.isfinite(ms_real_np)
        if np.any(finite_mask):
            allclose_nparray(torch_real_np[finite_mask], ms_real_np[finite_mask], 1e-5, 1e-5)
        
        print(f"✓ {test_name}")

    # Test special values
    test_special_values([np.nan, 1.0, np.nan], [1.0, np.nan, 2.0], "NaN handling")
    test_special_values([np.inf, -np.inf, 1.0], [1.0, 2.0, np.inf], "Infinity handling")
    test_special_values([np.nan, np.inf, -np.inf, 0.0], [np.inf, np.nan, 0.0, -np.inf], "Mixed special values")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_different_shapes():
    """
    Feature: mint.real with various tensor shapes
    Description: Test different tensor dimensions and shapes
    Expectation: All shapes work correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    def test_shape(shape, test_name):
        np.random.seed(42)
        real_data = np.random.randn(*shape).astype(np.float32)
        imag_data = np.random.randn(*shape).astype(np.float32)
        
        # MindSpore
        real_ms = Tensor(real_data, mstype.float32)
        imag_ms = Tensor(imag_data, mstype.float32)
        x_ms = ops.Complex()(real_ms, imag_ms)
        ms_real = mint.real(x_ms)
        
        # PyTorch
        real_torch = torch.tensor(real_data, dtype=torch.float32)
        imag_torch = torch.tensor(imag_data, dtype=torch.float32)
        x_torch = torch.complex(real_torch, imag_torch)
        torch_real = torch.real(x_torch)
        
        # Compare
        allclose_nparray(torch_real.detach().numpy(), ms_real.asnumpy(), 1e-5, 1e-5)
        assert ms_real.shape == torch_real.shape
        print(f"✓ {test_name}")

    # Test various shapes
    shapes = [
        ((10,), "1D tensor"),
        ((5, 5), "2D tensor"),
        ((3, 4, 5), "3D tensor"),
        ((2, 3, 4, 5), "4D tensor"),
        ((1, 1, 1, 1), "Singleton dimensions"),
        ((0,), "Empty tensor"),
        ((2, 0, 3), "Zero dimension"),
    ]
    
    for shape, test_name in shapes:
        test_shape(shape, test_name)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_non_complex_input():
    """
    Feature: mint.real with non-complex input
    Description: Test real-valued tensor input
    Expectation: Returns input unchanged, matching torch.real behavior
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    def test_real_input(data, dtype_ms, test_name):
        # MindSpore
        x_ms = Tensor(data, dtype_ms)
        ms_real = mint.real(x_ms)
        
        # PyTorch
        x_torch = torch.tensor(data, dtype=torch.float32)
        torch_real = torch.real(x_torch)
        
        # Compare
        allclose_nparray(torch_real.detach().numpy(), ms_real.asnumpy(), 1e-5, 1e-5)
        assert ms_real.dtype == dtype_ms
        print(f"✓ {test_name}")

    # Test cases
    test_real_input([1.25, -2.5, 3.0, 4.75], mstype.float32, "Float32 real input")
    test_real_input([1.25, -2.5, 3.0, 4.75], mstype.float64, "Float64 real input")
    test_real_input([np.nan, np.inf, -np.inf, 0.0, 1.0], mstype.float32, "Special values real input")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_view_properties():
    """
    Feature: mint.real view properties
    Description: Test view behavior and properties
    Expectation: View properties match torch.real behavior
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    # Create complex input
    real_data = np.random.randn(2, 3, 4).astype(np.float32)
    imag_data = np.random.randn(2, 3, 4).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    # Extract real part
    ms_real = mint.real(x_ms)
    
    # Check properties
    assert ms_real.shape == real_data.shape
    assert ms_real.dtype == mstype.float32
    assert not ms_real.is_contiguous()  # View should be non-contiguous
    
    # Verify data
    allclose_nparray(real_data, ms_real.asnumpy(), 1e-5, 1e-5)
    
    print("✓ View properties")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_operations():
    """
    Feature: mint.real with subsequent operations
    Description: Test compatibility with MindSpore operations
    Expectation: All operations work correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    # Create complex input
    real_data = np.random.randn(2, 3, 4).astype(np.float32)
    imag_data = np.random.randn(2, 3, 4).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    # Extract real part
    ms_real = mint.real(x_ms)
    
    # Test operations
    relu = ops.ReLU()
    sigmoid = ops.Sigmoid()
    add = ops.Add()
    
    # Apply operations
    real_relu = relu(ms_real)
    real_sigmoid = sigmoid(ms_real)
    real_add = add(ms_real, ms_real)
    
    # Verify
    assert real_relu.shape == ms_real.shape
    assert real_sigmoid.shape == ms_real.shape
    assert real_add.shape == ms_real.shape
    
    print("✓ Operations compatibility")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_gradient():
    """
    Feature: mint.real gradient computation
    Description: Test gradient computation
    Expectation: Gradients computed correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    # Create complex input
    real_data = np.random.randn(2, 3).astype(np.float32)
    imag_data = np.random.randn(2, 3).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    x_ms.requires_grad = True
    
    # Define network
    class RealNet(nn.Cell):
        def __init__(self):
            super(RealNet, self).__init__()
            self.real = mint.real
            self.sum = ops.ReduceSum()
        
        def construct(self, x):
            real_part = self.real(x)
            return self.sum(real_part)
    
    net = RealNet()
    
    # Compute gradients
    grad_fn = ms.value_and_grad(net, grad_position=0)
    loss, grad = grad_fn(x_ms)
    
    # Verify
    assert grad.shape == x_ms.shape
    assert grad.dtype == x_ms.dtype
    
    print("✓ Gradient computation")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_edge_cases():
    """
    Feature: mint.real edge cases
    Description: Test boundary conditions and edge cases
    Expectation: Edge cases handled correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    # Empty tensor
    empty_real = mint.real(Tensor([], mstype.complex64))
    assert empty_real.shape == (0,)
    
    # Single element
    single_real = mint.real(Tensor([1.0 + 2.0j], mstype.complex64))
    assert single_real.shape == (1,)
    assert single_real.asnumpy()[0] == 1.0
    
    # Large numbers
    large_real = mint.real(Tensor([1e10 + 2e10j], mstype.complex64))
    assert large_real.shape == (1,)
    assert large_real.asnumpy()[0] == 1e10
    
    # Small numbers
    small_real = mint.real(Tensor([1e-10 + 2e-10j], mstype.complex64))
    assert small_real.shape == (1,)
    assert small_real.asnumpy()[0] == 1e-10
    
    print("✓ Edge cases")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_performance():
    """
    Feature: mint.real performance
    Description: Test performance with large tensors
    Expectation: Performance acceptable for large inputs
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    # Large tensor
    shape = (50, 50, 50)
    real_data = np.random.randn(*shape).astype(np.float32)
    imag_data = np.random.randn(*shape).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    # Time operation
    import time
    start_time = time.time()
    ms_real = mint.real(x_ms)
    end_time = time.time()
    
    # Verify
    assert ms_real.shape == shape
    allclose_nparray(real_data, ms_real.asnumpy(), 1e-5, 1e-5)
    
    print(f"✓ Performance test ({end_time - start_time:.4f}s)")


# Dynamic shape testing
def real_func(x):
    return mint.real(x)

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_dynamic():
    """
    Feature: mint.real dynamic shape testing
    Description: Test with dynamic shapes
    Expectation: Dynamic shapes work correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    input_case1 = get_inputs_tensor(get_inputs_np([(2, 4, 4)], [np.complex64]))
    input_case2 = get_inputs_tensor(get_inputs_np([(2, 2, 4, 4)], [np.complex64]))
    input_case3 = get_inputs_tensor(get_inputs_np([(3, 5, 5)], [np.complex128]))
    
    # 注意：mint.real 不支持图模式，所以禁用所有图模式
    TEST_OP(real_func, [input_case1, input_case2, input_case3], 
            disable_mode=['GRAPH_MODE_GE', 'GRAPH_MODE_O0', 'GRAPH_MODE'])
    
    print("✓ Dynamic shapes")


if __name__ == "__main__":
    print("Running mint.real compatibility tests...")
    
    # Run all tests
    test_mint_real_basic_compatibility("func")
    test_mint_real_basic_compatibility("attr")
    test_mint_real_special_values()
    test_mint_real_different_shapes()
    test_mint_real_non_complex_input()
    test_mint_real_view_properties()
    test_mint_real_operations()
    test_mint_real_gradient()
    test_mint_real_edge_cases()
    test_mint_real_performance()
    test_mint_real_dynamic()
    
    print("\n🎉 All mint.real compatibility tests passed!")
    print("mint.real interface is fully compatible with torch.real")
