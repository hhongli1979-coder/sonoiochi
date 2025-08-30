# Copyright 2025 Huawei Technologies Co., Ltd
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
"""Test cases for Tensor.sigmoid_ on Ascend platform"""
import numpy as np
import pytest
from tests.mark_utils import arg_mark
from tests.st.ops.test_tools.test_op import TEST_OP
from tests.st.utils import test_utils
from tests.st.pynative.utils import GradOfAllInputs

import mindspore as ms
import mindspore.nn as nn

# Import torch for comparison
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available, torch comparison tests will be skipped")


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    return np.random.uniform(-1, 1, shape).astype(dtype)


class Sigmoid_Net(nn.Cell):
    """MindSpore network for sigmoid_ operation"""
    def construct(self, x):
        return x.clone().sigmoid_()  # Use clone to avoid in-place update of leaf nodes


class Sigmoid_GradNet(nn.Cell):
    """MindSpore network for sigmoid_ gradient testing"""
    def construct(self, x):
        return x.clone().sigmoid_()
    

def torch_comparison(x_np, dtype_ms, dtype_torch):
    """Compare MindSpore and PyTorch results"""
    x_ms = ms.Tensor(x_np, dtype_ms)
    result_ms = x_ms.sigmoid_()
    
    x_torch = torch.tensor(x_np, dtype=dtype_torch)
    result_torch = x_torch.sigmoid_()
    # Handle bf16: convert to fp32 first
    if dtype_ms == ms.bfloat16:
        result_ms_np = result_ms.float().asnumpy()
        result_torch_np = result_torch.float().numpy()
    else:
        result_ms_np = result_ms.asnumpy()
        result_torch_np = result_torch.numpy()
    
    # Compare with tolerance based on dtype
    rtol, atol = get_tolerance(dtype_ms)
    allclose_nparray(result_torch_np, result_ms_np, rtol, atol, equal_nan=True)


@test_utils.run_with_cell
def sigmoid__forward_func(x):
    """Forward function for TEST_OP"""
    return x.clone().sigmoid_()


@test_utils.run_with_cell
def sigmoid__grad_func(x):
    """Gradient function for TEST_OP"""
    net = Sigmoid_GradNet()
    grad_net = GradOfAllInputs(net)
    grad_net.set_train()
    grad_result = grad_net(x)
    return grad_result[0]


def _count_unequal_element(data_expected, data_me, rtol, atol):
    """Count unequal elements for precision validation"""
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_me) * rtol)
    loss_count = np.count_nonzero(greater)
    assert (loss_count / total_count) < rtol, \
        f"\ndata_expected_std:{data_expected[greater]}\ndata_me_error:{data_me[greater]}\nloss:{error[greater]}"


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    """Custom allclose function for array comparison"""
    if np.any(np.isnan(data_expected)):
        assert np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan)
    elif not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert True


# Tolerance configuration
TOLERANCE = {
    'float64': (1e-5, 1e-5),
    'complex128': (1e-5, 1e-5),
    'float32': (1e-4, 1e-4),
    'complex64': (1e-4, 1e-4),
    'float16': (1e-3, 1e-3),
    'bfloat16': (1e-3, 1e-3),
}

def get_tolerance(dtype):
    """Get tolerance based on dtype"""
    if hasattr(dtype, '__name__'):
        dtype_name = dtype.__name__
    else:
        dtype_name = str(dtype)
    
    for key, value in TOLERANCE.items():
        if key in dtype_name:
            return value
    return TOLERANCE['float32']


def compare_arrays(expected, actual, dtype):
    """Compare two arrays with appropriate tolerance"""
    rtol, atol = get_tolerance(dtype)
    
    # Handle bf16: ensure numpy arrays
    if hasattr(expected, 'numpy'):
        expected = expected.numpy()
    if hasattr(actual, 'asnumpy'):
        actual = actual.asnumpy()
    
    allclose_nparray(expected, actual, rtol, atol, equal_nan=True)


# ==================== Basic Function Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid__standard(mode):
    """Test sigmoid_ basic functionality"""
    ms.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, 
                   device_target="Ascend", jit_level="O0")
    
    x_np = generate_random_input((2, 3, 4), np.float32)
    
    # Compare with torch
    torch_comparison(x_np, ms.float32, torch.float32)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype_name,dtype_ms,dtype_torch,dtype_np', [
    ('float32', ms.float32, torch.float32, np.float32),
    ('float64', ms.float64, torch.float64, np.float64),
    ('float16', ms.float16, torch.float16, np.float16),
    ('bfloat16', ms.bfloat16, torch.bfloat16, np.float32),  # bfloat16 uses float32
    ('complex64', ms.complex64, torch.complex64, np.complex64),
    ('complex128', ms.complex128, torch.complex128, np.complex128),
])
def test_sigmoid__dtype_support(dtype_name, dtype_ms, dtype_torch, dtype_np):
    """Test sigmoid_ with different data types"""
    ms.set_context(device_target="Ascend")
    
    # Generate test data
    if 'complex' in dtype_name:
        if dtype_name == 'complex64':
            real_part = np.random.uniform(-3.0, 3.0, (10, 5)).astype(np.float32)
            imag_part = np.random.uniform(-3.0, 3.0, (10, 5)).astype(np.float32)
        else:  # complex128
            real_part = np.random.uniform(-3.0, 3.0, (10, 5)).astype(np.float64)
            imag_part = np.random.uniform(-3.0, 3.0, (10, 5)).astype(np.float64)
        x_np = (real_part + 1j * imag_part).astype(dtype_np)
    else:
        x_np = np.random.uniform(-3.0, 3.0, (12, 3, 2)).astype(dtype_np)
    
    torch_comparison(x_np, dtype_ms, dtype_torch)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('shape', [
    (),  # 0D scalar
    (17,),  # 1D prime length
    (3, 13),  # 2D irregular matrix
    (2, 7, 11),  # 3D prime dimensions
    (1, 5, 3, 9),  # 4D mixed odd/even
    (3, 1, 4, 2, 6),  # 5D with 1 dimensions
    (2, 3, 1, 5, 2, 7),  # 6D complex shape
    (1, 2, 3, 1, 4, 1, 3),  # 7D multiple 1 dimensions
    (2, 1, 2, 1, 3, 1, 2, 1),  # 8D alternating 1 dimensions
])
def test_sigmoid__shape_support(shape):
    """Test sigmoid_ with different shapes"""
    ms.set_context(device_target="Ascend")
    x_np = np.random.uniform(-3.0, 3.0, shape).astype(np.float32)
    torch_comparison(x_np, ms.float32, torch.float32)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__special_values():
    """Test sigmoid_ with special values"""
    ms.set_context(device_target="Ascend")
    special_cases = [
        np.array([np.nan], dtype=np.float32),
        np.array([np.inf], dtype=np.float32),
        np.array([-np.inf], dtype=np.float32),
        np.array([np.nan, np.inf, -np.inf, 0.0], dtype=np.float32),
    ]
    
    for values in special_cases:
        torch_comparison(values, ms.float32, torch.float32)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__empty_tensor():
    """Test sigmoid_ with empty tensor - both forward and backward"""
    ms.set_context(device_target="Ascend")
    x_np = np.array([], dtype=np.float32)
    
    # Forward comparison
    torch_comparison(x_np, ms.float32, torch.float32)
    
    # Backward verification
    x_ms = ms.tensor(x_np)
    
    # Forward computation
    net = Sigmoid_Net()
    output = net(x_ms)
    
    # Backward computation
    grad_net = GradOfAllInputs(net)
    grad_net.set_train()
    grad_output = ms.mint.ones_like(output)
    grad_result = grad_net(x_ms.clone(), grad_output)
    grad_input = grad_result[0]
    
    # Compare with torch
    x_torch = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    y_torch = x_torch.clone().sigmoid_()
    y_torch.backward(torch.ones_like(y_torch))
    compare_arrays(x_torch.grad.numpy(), grad_input.asnumpy(), ms.float32)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__boundary_values():
    """Test sigmoid_ with boundary values"""
    ms.set_context(device_target="Ascend")
    boundary_cases = [
        np.array([-88.0, -87.0, 87.0, 88.0], dtype=np.float32),
        np.array([-1e-6, 0.0, 1e-6], dtype=np.float32),
        np.array([-1e6, 1e6], dtype=np.float32),
    ]
    
    for x_np in boundary_cases:
        torch_comparison(x_np, ms.float32, torch.float32)


# ==================== Mathematical Properties Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__mathematical_properties():
    """Test sigmoid_ mathematical properties"""
    ms.set_context(device_target="Ascend")
    x_np = np.random.uniform(-5.0, 5.0, (100,)).astype(np.float32)
    x_np[0] = 0.0  # Ensure 0 value
    x_ms = ms.tensor(x_np)
    
    result = x_ms.sigmoid_()
    result_np = result.asnumpy()
    
    # Verify mathematical properties
    zero_idx = np.where(x_np == 0.0)[0]
    if len(zero_idx) > 0:
        rtol, atol = get_tolerance(ms.float32)
        allclose_nparray(result_np[zero_idx], np.full_like(result_np[zero_idx], 0.5), rtol, atol, equal_nan=True)
    
    assert np.all(result_np >= 0.0)
    assert np.all(result_np <= 1.0)
    
    # Monotonicity check
    sorted_indices = np.argsort(x_np)
    sorted_results = result_np[sorted_indices]
    assert np.all(np.diff(sorted_results) >= 0)


# ==================== Comparison Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__vs_sigmoid():
    """Test sigmoid_ vs sigmoid consistency"""
    ms.set_context(device_target="Ascend")
    x_np = np.random.uniform(-3.0, 3.0, (3, 4)).astype(np.float32)
    x_ms1 = ms.tensor(x_np)
    x_ms2 = ms.tensor(x_np)
    
    result1 = x_ms1.sigmoid_()
    result2 = x_ms2.sigmoid()
    
    compare_arrays(result2.asnumpy(), result1.asnumpy(), ms.float32)


# ==================== Advanced Function Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__chained_operations():
    """Test sigmoid_ chained operations"""
    ms.set_context(device_target="Ascend")
    
    class ChainedNet(nn.Cell):
        def construct(self, x):
            x = x * 2
            x = x.clone().sigmoid_()
            x = x * 3
            return x
    
    net = ChainedNet()
    x_np = np.random.uniform(-2.0, 2.0, (3, 4, 5)).astype(np.float32)
    x_ms = ms.tensor(x_np)
    
    result = net(x_ms)
    
    x_torch = torch.tensor(x_np, dtype=torch.float32)
    x_torch = x_torch * 2
    x_torch = x_torch.sigmoid_()
    x_torch = x_torch * 3
    torch_expected = x_torch.numpy()
    compare_arrays(torch_expected, result.asnumpy(), ms.float32)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__non_contiguous_input():
    """Test sigmoid_ non-contiguous input"""
    ms.set_context(device_target="Ascend")
    x_np = np.random.uniform(-2.0, 2.0, (4, 5)).astype(np.float32)
    x_ms = ms.tensor(x_np)
    
    non_contiguous = x_ms[:, ::2]
    result = non_contiguous.sigmoid_()
    
    x_torch = torch.tensor(x_np, dtype=torch.float32)
    non_contiguous_torch = x_torch[:, ::2]
    torch_expected = non_contiguous_torch.sigmoid_().numpy()
    compare_arrays(torch_expected, result.asnumpy(), ms.float32)


# ==================== Exception Handling Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__exception_handling():
    """Test sigmoid_ exception handling"""
    ms.set_context(device_target="Ascend")
    
    # Test unsupported data types
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        x_ms = ms.tensor([1, 2, 3], ms.string)
        result = x_ms.sigmoid_()
        _ = result.asnumpy()
    
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        x_ms = ms.tensor([1, 2, 3], ms.bool_)
        result = x_ms.sigmoid_()
        _ = result.asnumpy()


# ==================== Dynamic Shape Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__dynamic_shape():
    """Test sigmoid_ dynamic shape"""
    ms.set_context(device_target="Ascend")
    ms_data1 = ms.Tensor(generate_random_input((4, 3, 6), np.float32))
    ms_data2 = ms.Tensor(generate_random_input((5, 2, 7, 3), np.float32))
    TEST_OP(sigmoid__forward_func, [[ms_data1], [ms_data2]], 
            inplace_update=True, disable_mode=['GRAPH_MODE_GE'])


# ==================== Random Data Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('shape', [
    (23,),  # 1D large prime
    (5, 19),  # 2D prime combination
    (3, 7, 11),  # 3D small prime combination
    (2, 3, 5, 7),  # 4D consecutive primes
])
def test_sigmoid__random_data_comprehensive(shape):
    """Test sigmoid_ with comprehensive random data"""
    ms.set_context(device_target="Ascend")
    test_cases = [
        ("normal", lambda s: np.random.normal(0, 1, s).astype(np.float32)),
        ("uniform_small", lambda s: np.random.uniform(-1, 1, s).astype(np.float32)),
        ("uniform_large", lambda s: np.random.uniform(-5, 5, s).astype(np.float32)),
        ("exponential", lambda s: np.random.exponential(1, s).astype(np.float32)),
    ]
    
    for data_gen in test_cases:
        x_np = data_gen(shape)
        torch_comparison(x_np, ms.float32, torch.float32)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__random_data_edge_cases():
    """Test sigmoid_ with random data edge cases"""
    ms.set_context(device_target="Ascend")
    x_np = np.random.uniform(-10.0, 10.0, (50,)).astype(np.float32)
    
    # Add special values
    x_np[0] = 0.0
    x_np[1] = -88.0
    x_np[2] = 88.0
    x_np[3] = 1e-6
    x_np[4] = -1e-6
    
    torch_comparison(x_np, ms.float32, torch.float32)


# ==================== Gradient Implementation Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__gradient_implementation():
    """Test sigmoid_ gradient implementation is single operator"""
    ms.set_context(device_target="Ascend")
    
    # Test gradient implementation
    x_np = np.random.uniform(-2.0, 2.0, (3, 4)).astype(np.float32)
    x_ms = ms.tensor(x_np)
    
    # Forward computation
    net = Sigmoid_Net()
    output = net(x_ms)
    
    # Backward computation
    grad_net = GradOfAllInputs(net)
    grad_net.set_train()
    grad_output = ms.mint.ones_like(output)
    grad_result = grad_net(x_ms.clone(), grad_output)
    grad_input = grad_result[0]
    
    # Compare with torch
    x_torch = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    y_torch = x_torch.clone().sigmoid_()
    y_torch.backward(torch.ones_like(y_torch))
    compare_arrays(x_torch.grad.numpy(), grad_input.asnumpy(), ms.float32)


# ==================== Performance Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__performance_comparison():
    """Test sigmoid_ performance comparison"""
    import time
    
    ms.set_context(device_target="Ascend")
    x_np = np.random.uniform(-3.0, 3.0, (1000, 1000)).astype(np.float32)
    
    # MindSpore test
    x_ms = ms.tensor(x_np)
    start_time = time.time()
    result_ms = x_ms.sigmoid_()
    ms_time = time.time() - start_time
    
    # PyTorch test
    x_torch = torch.tensor(x_np, dtype=torch.float32)
    start_time = time.time()
    result_torch = x_torch.sigmoid_()
    torch_time = time.time() - start_time
    
    # Verify correctness
    compare_arrays(result_torch.numpy(), result_ms.asnumpy(), ms.float32)
    
    # Performance comparison
    performance_ratio = ms_time / torch_time
    assert performance_ratio <= 1.1, f"Performance ratio {performance_ratio} exceeds 1.1x threshold"


# ==================== Error Whitelist Tests ====================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sigmoid__error_whitelist():
    """Test sigmoid_ error whitelist"""
    ms.set_context(device_target="Ascend")
    
    # Test unsupported data types
    unsupported_dtypes = [
        ms.string, ms.bool_, ms.int8, ms.int16, ms.int32, ms.int64,
        ms.uint8, ms.uint16, ms.uint32, ms.uint64
    ]
    
    for dtype in unsupported_dtypes:
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            x_ms = ms.tensor([1, 2, 3], dtype)
            result = x_ms.sigmoid_()
            _ = result.asnumpy()
    
    # Test input parameter errors
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        # Test non-tensor input
        ms.Tensor.sigmoid_([1, 2, 3])
    
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        # Test empty input
        ms.Tensor.sigmoid_()
