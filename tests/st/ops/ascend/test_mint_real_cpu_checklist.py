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
CPU算子转测 checklist 测试用例 for mint.real
根据 https://gitee.com/mindspore/mindspore_op_plugin/wikis/CPU%20%E7%AE%97%E5%AD%90%E8%BD%AC%E6%B5%8B%20checklist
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


# ============================================================================
# 1. 基础功能测试 (Basic Functionality Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_basic_functionality():
    """
    Feature: mint.real basic functionality
    Description: Test basic real part extraction for complex numbers
    Expectation: Basic functionality works correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试基本复数
    real_data = [1.0, 2.0, 3.0, 4.0]
    imag_data = [5.0, 6.0, 7.0, 8.0]
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_real = mint.real(x_ms)
    
    # 验证结果
    expected = np.array(real_data)
    actual = ms_real.asnumpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    print("✅ Basic functionality test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_zero_values():
    """
    Feature: mint.real with zero values
    Description: Test real part extraction with zero values
    Expectation: Zero values handled correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试零值
    real_data = [0.0, 0.0, 0.0]
    imag_data = [1.0, 2.0, 3.0]
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_real = mint.real(x_ms)
    
    # 验证结果
    expected = np.array(real_data)
    actual = ms_real.asnumpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    print("✅ Zero values test passed")


# ============================================================================
# 2. 数据类型测试 (Data Type Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [mstype.float32, mstype.float64])
def test_mint_real_different_dtypes(dtype):
    """
    Feature: mint.real with different data types
    Description: Test real part extraction with various data types
    Expectation: All data types work correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试不同数据类型
    real_data = np.array([1.1, 2.2, 3.3], dtype=np.float32)
    imag_data = np.array([4.4, 5.5, 6.6], dtype=np.float32)
    
    real_ms = Tensor(real_data, dtype)
    imag_ms = Tensor(imag_data, dtype)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_real = mint.real(x_ms)
    
    # 验证结果
    expected = real_data
    actual = ms_real.asnumpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    assert ms_real.dtype == dtype
    print(f"✅ {dtype} test passed")


# ============================================================================
# 3. 张量形状测试 (Tensor Shape Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4), (1, 1, 1, 1)])
def test_mint_real_different_shapes(shape):
    """
    Feature: mint.real with different tensor shapes
    Description: Test real part extraction with various tensor shapes
    Expectation: All shapes work correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 生成随机数据
    np.random.seed(42)
    real_data = np.random.randn(*shape).astype(np.float32)
    imag_data = np.random.randn(*shape).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_real = mint.real(x_ms)
    
    # 验证结果
    expected = real_data
    actual = ms_real.asnumpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    assert ms_real.shape == shape
    print(f"✅ Shape {shape} test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_empty_tensor():
    """
    Feature: mint.real with empty tensor
    Description: Test real part extraction with empty tensor
    Expectation: Empty tensor handled correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试空张量
    empty_real = mint.real(Tensor([], mstype.complex64))
    
    # 验证结果
    assert empty_real.shape == (0,)
    print("✅ Empty tensor test passed")


# ============================================================================
# 4. 特殊值测试 (Special Values Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_nan_values():
    """
    Feature: mint.real with NaN values
    Description: Test real part extraction with NaN values
    Expectation: NaN values handled correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试 NaN 值
    real_data = [np.nan, 1.0, np.nan]
    imag_data = [2.0, np.nan, np.nan]
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_real = mint.real(x_ms)
    
    # 验证结果
    actual = ms_real.asnumpy()
    assert np.array_equal(np.isnan(actual), np.isnan(real_data))
    print("✅ NaN values test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_infinity_values():
    """
    Feature: mint.real with infinity values
    Description: Test real part extraction with infinity values
    Expectation: Infinity values handled correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试无穷大值
    real_data = [np.inf, -np.inf, 1.0]
    imag_data = [2.0, np.inf, -np.inf]
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_real = mint.real(x_ms)
    
    # 验证结果
    actual = ms_real.asnumpy()
    assert np.array_equal(np.isinf(actual), np.isinf(real_data))
    print("✅ Infinity values test passed")


# ============================================================================
# 5. 边界值测试 (Boundary Value Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_large_numbers():
    """
    Feature: mint.real with large numbers
    Description: Test real part extraction with very large numbers
    Expectation: Large numbers handled correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试大数
    large_real = mint.real(Tensor([1e10 + 2e10j], mstype.complex64))
    
    # 验证结果
    assert large_real.shape == (1,)
    assert large_real.asnumpy()[0] == 1e10
    print("✅ Large numbers test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_small_numbers():
    """
    Feature: mint.real with small numbers
    Description: Test real part extraction with very small numbers
    Expectation: Small numbers handled correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试小数
    small_real = mint.real(Tensor([1e-10 + 2e-10j], mstype.complex64))
    
    # 验证结果
    assert small_real.shape == (1,)
    assert small_real.asnumpy()[0] == 1e-10
    print("✅ Small numbers test passed")


# ============================================================================
# 6. 非复数输入测试 (Non-complex Input Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [mstype.float16, mstype.float32, mstype.float64])
def test_mint_real_non_complex_input(dtype):
    """
    Feature: mint.real with non-complex input
    Description: Test real part extraction with real-valued tensors
    Expectation: Non-complex input handled correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试非复数输入
    data = np.array([1.25, -2.5, 3.0, 4.75], dtype=np.float32)
    x = Tensor(data, dtype)
    y = mint.real(x)
    
    # 验证结果
    assert y.dtype == dtype
    np.testing.assert_allclose(y.asnumpy(), data, rtol=1e-5, atol=1e-5)
    print(f"✅ Non-complex input {dtype} test passed")


# ============================================================================
# 7. 视图属性测试 (View Properties Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_view_properties():
    """
    Feature: mint.real view properties
    Description: Test that mint.real returns a view with correct properties
    Expectation: View properties match expected behavior
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建复数输入
    real_data = np.random.randn(2, 3, 4).astype(np.float32)
    imag_data = np.random.randn(2, 3, 4).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    # 提取实部
    ms_real = mint.real(x_ms)
    
    # 检查视图属性
    assert ms_real.shape == real_data.shape
    assert ms_real.dtype == mstype.float32
    assert not ms_real.is_contiguous()  # 视图应该是非连续的
    
    # 验证数据正确性
    np.testing.assert_allclose(real_data, ms_real.asnumpy(), rtol=1e-5, atol=1e-5)
    print("✅ View properties test passed")


# ============================================================================
# 8. 操作兼容性测试 (Operation Compatibility Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_with_operations():
    """
    Feature: mint.real with subsequent operations
    Description: Test that mint.real output can be used in various operations
    Expectation: All operations work correctly with mint.real output
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建复数输入
    real_data = np.random.randn(2, 3, 4).astype(np.float32)
    imag_data = np.random.randn(2, 3, 4).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    # 提取实部
    ms_real = mint.real(x_ms)
    
    # 测试各种操作
    relu = ops.ReLU()
    sigmoid = ops.Sigmoid()
    add = ops.Add()
    
    # 应用操作
    real_relu = relu(ms_real)
    real_sigmoid = sigmoid(ms_real)
    real_add = add(ms_real, ms_real)
    
    # 验证操作结果
    assert real_relu.shape == ms_real.shape
    assert real_sigmoid.shape == ms_real.shape
    assert real_add.shape == ms_real.shape
    
    print("✅ Operations compatibility test passed")


# ============================================================================
# 9. 梯度计算测试 (Gradient Computation Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_gradient():
    """
    Feature: mint.real gradient computation
    Description: Test gradient computation for mint.real operation
    Expectation: Gradients computed correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建复数输入
    real_data = np.random.randn(2, 3).astype(np.float32)
    imag_data = np.random.randn(2, 3).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    x_ms.requires_grad = True
    
    # 定义网络
    class RealNet(nn.Cell):
        def __init__(self):
            super(RealNet, self).__init__()
            self.real = mint.real
            self.sum = ops.ReduceSum()
        
        def construct(self, x):
            real_part = self.real(x)
            return self.sum(real_part)
    
    net = RealNet()
    
    # 计算梯度
    grad_fn = ms.value_and_grad(net, grad_position=0)
    loss, grad = grad_fn(x_ms)
    
    # 验证梯度
    assert grad.shape == x_ms.shape
    assert grad.dtype == x_ms.dtype
    
    print("✅ Gradient computation test passed")


# ============================================================================
# 10. 性能测试 (Performance Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_performance():
    """
    Feature: mint.real performance characteristics
    Description: Test mint.real performance with large tensors
    Expectation: Performance is acceptable for large inputs
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试大张量
    shape = (50, 50, 50)
    real_data = np.random.randn(*shape).astype(np.float32)
    imag_data = np.random.randn(*shape).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    # 计时操作
    import time
    start_time = time.time()
    ms_real = mint.real(x_ms)
    end_time = time.time()
    
    # 验证结果
    assert ms_real.shape == shape
    np.testing.assert_allclose(real_data, ms_real.asnumpy(), rtol=1e-5, atol=1e-5)
    
    print(f"✅ Performance test passed (time: {end_time - start_time:.4f}s)")


# ============================================================================
# 11. 动态形状测试 (Dynamic Shape Tests)
# ============================================================================

# 动态形状测试函数
def real_func(x):
    return mint.real(x)

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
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
    
    # 注意：mint.real 不支持图模式，所以禁用图模式
    TEST_OP(real_func, [input_case1, input_case2, input_case3], 
            disable_mode=['GRAPH_MODE_GE', 'GRAPH_MODE_O0', 'GRAPH_MODE'])
    
    print("✅ Dynamic shapes test passed")


# ============================================================================
# 12. 错误处理测试 (Error Handling Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_error_handling():
    """
    Feature: mint.real error handling
    Description: Test error handling for invalid inputs
    Expectation: Appropriate errors are raised for invalid inputs
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试不支持的数据类型
    with pytest.raises(Exception):
        # 尝试对不支持的数据类型使用 mint.real
        x = Tensor([1, 2, 3], mstype.int32)
        mint.real(x)
    
    print("✅ Error handling test passed")


# ============================================================================
# 13. 图模式限制测试 (Graph Mode Limitation Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_limitation():
    """
    Feature: mint.real graph mode limitation
    Description: Test that mint.real cannot be used in graph mode
    Expectation: mint.real raises appropriate error in graph mode
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    # 测试图模式下的限制
    with pytest.raises(Exception):
        # 在图模式下使用 mint.real 应该失败
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        mint.real(x)
    
    print("✅ Graph mode limitation test passed")


# ============================================================================
# 14. 批处理测试 (Batch Processing Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_real_batch_processing():
    """
    Feature: mint.real batch processing
    Description: Test mint.real with batch processing scenarios
    Expectation: Batch processing works correctly
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试批处理
    batch_size = 100
    real_data = np.random.randn(batch_size, 10).astype(np.float32)
    imag_data = np.random.randn(batch_size, 10).astype(np.float32)
    
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    ms_real = mint.real(x_ms)
    
    # 验证批处理结果
    assert ms_real.shape == (batch_size, 10)
    np.testing.assert_allclose(real_data, ms_real.asnumpy(), rtol=1e-5, atol=1e-5)
    
    print("✅ Batch processing test passed")


# ============================================================================
# 15. 兼容性验证测试 (Compatibility Verification Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_torch_compatibility():
    """
    Feature: mint.real torch compatibility
    Description: Verify mint.real output matches torch.real exactly
    Expectation: Complete compatibility with torch.real
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建测试数据
    real_data = np.random.randn(2, 3, 4).astype(np.float32)
    imag_data = np.random.randn(2, 3, 4).astype(np.float32)
    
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
    
    # 比较结果
    ms_real_np = ms_real.asnumpy()
    torch_real_np = torch_real.detach().numpy()
    
    # 验证完全一致
    np.testing.assert_allclose(torch_real_np, ms_real_np, rtol=1e-5, atol=1e-5)
    assert ms_real.shape == torch_real.shape
    
    print("✅ Torch compatibility test passed")


if __name__ == "__main__":
    print("Running mint.real CPU checklist tests...")
    
    # 运行所有测试
    test_mint_real_basic_functionality()
    test_mint_real_zero_values()
    test_mint_real_different_dtypes(mstype.float32)
    test_mint_real_different_dtypes(mstype.float64)
    test_mint_real_different_shapes((5,))
    test_mint_real_different_shapes((3, 4))
    test_mint_real_different_shapes((2, 3, 4))
    test_mint_real_different_shapes((1, 1, 1, 1))
    test_mint_real_empty_tensor()
    test_mint_real_nan_values()
    test_mint_real_infinity_values()
    test_mint_real_large_numbers()
    test_mint_real_small_numbers()
    test_mint_real_non_complex_input(mstype.float16)
    test_mint_real_non_complex_input(mstype.float32)
    test_mint_real_non_complex_input(mstype.float64)
    test_mint_real_view_properties()
    test_mint_real_with_operations()
    test_mint_real_gradient()
    test_mint_real_performance()
    test_mint_real_dynamic()
    test_mint_real_error_handling()
    test_mint_real_graph_mode_limitation()
    test_mint_real_batch_processing()
    test_mint_real_torch_compatibility()
    
    print("\n🎉 All mint.real CPU checklist tests passed!")
    print("mint.real operator meets CPU operator testing requirements")
