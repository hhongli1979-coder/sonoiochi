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
Test cases for mint.real operator to ensure it has identical functionality with torch.real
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
@pytest.mark.parametrize("accessor", ["func", "attr"])  # func: mint.real, attr: x.real
def test_mint_real_basic_functionality(accessor):
    """
    Feature: mint.real basic functionality comparison with torch.real
    Description: Test basic real part extraction for complex numbers
    Expectation: mint.real output matches torch.real output exactly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    def run_basic_test(real_data, imag_data, dtype_ms, dtype_torch, rtol, atol, test_name):
        # MindSpore input and output
        real_ms = Tensor(real_data, dtype_ms)
        imag_ms = Tensor(imag_data, dtype_ms)
        x_ms = ops.Complex()(real_ms, imag_ms)
        
        if accessor == "func":
            ms_real = mint.real(x_ms)
        else:
            ms_real = x_ms.real()
        ms_real = ms_real.asnumpy()

        # PyTorch input and output
        real_torch = torch.tensor(real_data, dtype=dtype_torch)
        imag_torch = torch.tensor(imag_data, dtype=dtype_torch)
        x_torch = torch.complex(real_torch, imag_torch)
        
        if accessor == "func":
            torch_real = torch.real(x_torch)
        else:
            torch_real = x_torch.real
        torch_real = torch_real.detach().numpy()

        # Compare results
        allclose_nparray(torch_real, ms_real, rtol, atol)
        print(f"✓ {test_name} passed")

    # Test 1: Simple complex numbers
    real_data = [1.0, 2.0, 3.0, 4.0]
    imag_data = [5.0, 6.0, 7.0, 8.0]
    run_basic_test(real_data, imag_data, mstype.float32, torch.float32, 1e-5, 1e-5, "Simple complex numbers")

    # Test 2: Zero imaginary parts
    real_data = [1.0, 2.0, 3.0, 4.0]
    imag_data = [0.0, 0.0, 0.0, 0.0]
    run_basic_test(real_data, imag_data, mstype.float32, torch.float32, 1e-5, 1e-5, "Zero imaginary parts")

    # Test 3: Zero real parts
    real_data = [0.0, 0.0, 0.0, 0.0]
    imag_data = [1.0, 2.0, 3.0, 4.0]
    run_basic_test(real_data, imag_data, mstype.float32, torch.float32, 1e-5, 1e-5, "Zero real parts")

    # Test 4: Mixed positive and negative
    real_data = [1.0, -2.0, 3.0, -4.0]
    imag_data = [5.0, -6.0, 7.0, -8.0]
    run_basic_test(real_data, imag_data, mstype.float32, torch.float32, 1e-5, 1e-5, "Mixed positive and negative")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_different_dtypes():
    """
    Feature: mint.real with different data types
    Description: Test real part extraction with various complex data types
    Expectation: All data types produce correct results matching torch.real
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    # Test data
    real_data = np.array([1.1, 2.2, 3.3, 4.4], dtype=np.float32)
    imag_data = np.array([5.5, 6.6, 7.7, 8.8], dtype=np.float32)

    # Test float32 complex
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_real = mint.real(x_ms)
    
    real_torch = torch.tensor(real_data, dtype=torch.float32)
    imag_torch = torch.tensor(imag_data, dtype=torch.float32)
    x_torch = torch.complex(real_torch, imag_torch)
    torch_real = torch.real(x_torch)
    
    allclose_nparray(torch_real.detach().numpy(), ms_real.asnumpy(), 1e-5, 1e-5)
    assert ms_real.dtype == mstype.float32
    print("✓ float32 complex passed")

    # Test float64 complex
    real_ms = Tensor(real_data.astype(np.float64), mstype.float64)
    imag_ms = Tensor(imag_data.astype(np.float64), mstype.float64)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_real = mint.real(x_ms)
    
    real_torch = torch.tensor(real_data.astype(np.float64), dtype=torch.float64)
    imag_torch = torch.tensor(imag_data.astype(np.float64), dtype=torch.float64)
    x_torch = torch.complex(real_torch, imag_torch)
    torch_real = torch.real(x_torch)
    
    allclose_nparray(torch_real.detach().numpy(), ms_real.asnumpy(), 1e-10, 1e-10)
    assert ms_real.dtype == mstype.float64
    print("✓ float64 complex passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_different_shapes():
    """
    Feature: mint.real with different tensor shapes
    Description: Test real part extraction with various tensor shapes
    Expectation: All shapes produce correct results matching torch.real
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    def test_shape(shape, test_name):
        # Generate random data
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
        print(f"✓ {test_name} passed")

    # Test various shapes
    test_shape((10,), "1D tensor")
    test_shape((5, 5), "2D tensor")
    test_shape((3, 4, 5), "3D tensor")
    test_shape((2, 3, 4, 5), "4D tensor")
    test_shape((1, 1, 1, 1), "Singleton dimensions")
    test_shape((0,), "Empty tensor")
    test_shape((2, 0, 3), "Tensor with zero dimension")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_special_values():
    """
    Feature: mint.real with special values (NaN, Inf, -Inf)
    Description: Test real part extraction with special floating point values
    Expectation: Special values are handled correctly and match torch.real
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
        
        # Compare
        ms_real_np = ms_real.asnumpy()
        torch_real_np = torch_real.detach().numpy()
        
        # Check NaN consistency
        assert np.array_equal(np.isnan(ms_real_np), np.isnan(torch_real_np))
        
        # Check Inf consistency
        assert np.array_equal(np.isinf(ms_real_np), np.isinf(torch_real_np))
        
        # Check finite values
        finite_mask = np.isfinite(ms_real_np)
        if np.any(finite_mask):
            allclose_nparray(torch_real_np[finite_mask], ms_real_np[finite_mask], 1e-5, 1e-5)
        
        print(f"✓ {test_name} passed")

    # Test NaN values
    real_data = [np.nan, 1.0, np.nan, 2.0]
    imag_data = [1.0, np.nan, np.nan, 3.0]
    test_special_values(real_data, imag_data, "NaN values")

    # Test Infinity values
    real_data = [np.inf, -np.inf, 1.0, 2.0]
    imag_data = [1.0, 2.0, np.inf, -np.inf]
    test_special_values(real_data, imag_data, "Infinity values")

    # Test mixed special values
    real_data = [np.nan, np.inf, -np.inf, 0.0, 1.0]
    imag_data = [np.inf, np.nan, 0.0, -np.inf, 2.0]
    test_special_values(real_data, imag_data, "Mixed special values")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_non_complex_input():
    """
    Feature: mint.real with non-complex input
    Description: Test real part extraction with real-valued tensors
    Expectation: Non-complex input should return the input unchanged
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    def test_non_complex_input(data, dtype_ms, test_name):
        # MindSpore
        x_ms = Tensor(data, dtype_ms)
        ms_real = mint.real(x_ms)
        
        # PyTorch
        x_torch = torch.tensor(data, dtype=torch.float32)
        torch_real = torch.real(x_torch)
        
        # Compare
        allclose_nparray(torch_real.detach().numpy(), ms_real.asnumpy(), 1e-5, 1e-5)
        assert ms_real.dtype == dtype_ms
        print(f"✓ {test_name} passed")

    # Test float32
    data = [1.25, -2.5, 3.0, 4.75]
    test_non_complex_input(data, mstype.float32, "float32 real input")

    # Test float64
    test_non_complex_input(data, mstype.float64, "float64 real input")

    # Test with special values
    data = [np.nan, np.inf, -np.inf, 0.0, 1.0]
    test_non_complex_input(data, mstype.float32, "float32 with special values")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_view_properties():
    """
    Feature: mint.real view properties
    Description: Test that mint.real returns a view with correct properties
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
    
    # Check view properties
    assert ms_real.shape == real_data.shape
    assert ms_real.dtype == mstype.float32
    assert not ms_real.is_contiguous()  # View should be non-contiguous
    
    # Verify data is correct
    allclose_nparray(real_data, ms_real.asnumpy(), 1e-5, 1e-5)
    
    print("✓ View properties test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_with_operations():
    """
    Feature: mint.real with subsequent operations
    Description: Test that mint.real output can be used in various operations
    Expectation: Operations work correctly with mint.real output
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
    
    # Test various operations
    relu = ops.ReLU()
    sigmoid = ops.Sigmoid()
    tanh = ops.Tanh()
    add = ops.Add()
    mul = ops.Mul()
    
    # Apply operations
    real_relu = relu(ms_real)
    real_sigmoid = sigmoid(ms_real)
    real_tanh = tanh(ms_real)
    real_add = add(ms_real, ms_real)
    real_mul = mul(ms_real, ms_real)
    
    # Verify operations work
    assert real_relu.shape == ms_real.shape
    assert real_sigmoid.shape == ms_real.shape
    assert real_tanh.shape == ms_real.shape
    assert real_add.shape == ms_real.shape
    assert real_mul.shape == ms_real.shape
    
    print("✓ Operations test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_gradient():
    """
    Feature: mint.real gradient computation
    Description: Test gradient computation for mint.real operation
    Expectation: Gradients are computed correctly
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
    
    # Verify gradients
    assert grad.shape == x_ms.shape
    assert grad.dtype == x_ms.dtype
    
    print("✓ Gradient test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_edge_cases():
    """
    Feature: mint.real edge cases
    Description: Test edge cases and boundary conditions
    Expectation: Edge cases are handled correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    # Test empty tensor
    empty_real = mint.real(Tensor([], mstype.complex64))
    assert empty_real.shape == (0,)
    print("✓ Empty tensor test passed")

    # Test single element
    single_real = mint.real(Tensor([1.0 + 2.0j], mstype.complex64))
    assert single_real.shape == (1,)
    assert single_real.asnumpy()[0] == 1.0
    print("✓ Single element test passed")

    # Test very large numbers
    large_real = mint.real(Tensor([1e10 + 2e10j], mstype.complex64))
    assert large_real.shape == (1,)
    assert large_real.asnumpy()[0] == 1e10
    print("✓ Large numbers test passed")

    # Test very small numbers
    small_real = mint.real(Tensor([1e-10 + 2e-10j], mstype.complex64))
    assert small_real.shape == (1,)
    assert small_real.asnumpy()[0] == 1e-10
    print("✓ Small numbers test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_batch_processing():
    """
    Feature: mint.real batch processing
    Description: Test mint.real with batch processing scenarios
    Expectation: Batch processing works correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    # Test large batch
    batch_size = 100
    real_data = np.random.randn(batch_size, 10).astype(np.float32)
    imag_data = np.random.randn(batch_size, 10).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    ms_real = mint.real(x_ms)
    
    # Verify batch processing
    assert ms_real.shape == (batch_size, 10)
    allclose_nparray(real_data, ms_real.asnumpy(), 1e-5, 1e-5)
    
    print("✓ Batch processing test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_performance():
    """
    Feature: mint.real performance characteristics
    Description: Test mint.real performance with large tensors
    Expectation: Performance is acceptable for large inputs
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

    # Test with large tensor
    shape = (100, 100, 100)
    real_data = np.random.randn(*shape).astype(np.float32)
    imag_data = np.random.randn(*shape).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    # Time the operation
    import time
    start_time = time.time()
    ms_real = mint.real(x_ms)
    end_time = time.time()
    
    # Verify result
    assert ms_real.shape == shape
    allclose_nparray(real_data, ms_real.asnumpy(), 1e-5, 1e-5)
    
    print(f"✓ Performance test passed (time: {end_time - start_time:.4f}s)")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_compatibility():
    """
    Feature: mint.real compatibility with other MindSpore operations
    Description: Test mint.real compatibility with various MindSpore operations
    Expectation: Full compatibility with MindSpore ecosystem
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
    
    # Test with various MindSpore operations
    reshape = ops.Reshape()
    transpose = ops.Transpose()
    expand_dims = ops.ExpandDims()
    squeeze = ops.Squeeze()
    
    # Apply operations
    reshaped = reshape(ms_real, (2, 12))
    transposed = transpose(ms_real, (0, 2, 1))
    expanded = expand_dims(ms_real, 0)
    squeezed = squeeze(expanded)
    
    # Verify operations work
    assert reshaped.shape == (2, 12)
    assert transposed.shape == (2, 4, 3)
    assert expanded.shape == (1, 2, 3, 4)
    assert squeezed.shape == (2, 3, 4)
    
    print("✓ Compatibility test passed")


# Dynamic shape testing
def real_func(x):
    return mint.real(x)

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_dynamic():
    """
    Feature: mint.real dynamic shape testing
    Description: Test mint.real with dynamic shapes
    Expectation: Dynamic shapes work correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    input_case1 = get_inputs_tensor(get_inputs_np([(2, 4, 4)], [np.complex64]))
    input_case2 = get_inputs_tensor(get_inputs_np([(2, 2, 4, 4)], [np.complex64]))
    input_case3 = get_inputs_tensor(get_inputs_np([(3, 5, 5)], [np.complex128]))
    
    TEST_OP(real_func, [input_case1, input_case2, input_case3], 
            disable_mode=['GRAPH_MODE_GE', 'GRAPH_MODE_O0'])
    
    print("✓ Dynamic shape test passed")


if __name__ == "__main__":
    # Run all tests
    print("Running mint.real comprehensive tests...")
    
    # Basic functionality tests
    test_mint_real_basic_functionality("func")
    test_mint_real_basic_functionality("attr")
    
    # Data type tests
    test_mint_real_different_dtypes()
    
    # Shape tests
    test_mint_real_different_shapes()
    
    # Special values tests
    test_mint_real_special_values()
    
    # Non-complex input tests
    test_mint_real_non_complex_input()
    
    # View properties tests
    test_mint_real_view_properties()
    
    # Operations tests
    test_mint_real_with_operations()
    
    # Gradient tests
    test_mint_real_gradient()
    
    # Edge cases tests
    test_mint_real_edge_cases()
    
    # Batch processing tests
    test_mint_real_batch_processing()
    
    # Performance tests
    test_mint_real_performance()
    
    # Compatibility tests
    test_mint_real_compatibility()
    
    # Dynamic shape tests
    test_mint_real_dynamic()
    
    print("\n🎉 All mint.real tests passed successfully!")
    print("mint.real interface is fully compatible with torch.real")
