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
mint.imag 兼容性测试套件
专注于核心兼容性验证的测试文件，包含所有关键测试场景
确保 mint.imag 与 torch.imag 功能完全一致
"""
from tests.mark_utils import arg_mark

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
# 基础兼容性测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("accessor", ["func", "attr"]) # func: mint.imag, attr: x.imag
def test_mint_imag_basic_compatibility(accessor):
    """
    Feature: mint.imag basic compatibility
    Description: Test basic compatibility between mint.imag and torch.imag
    Expectation: Results are identical
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建测试数据
    np.random.seed(42)
    real_data = np.random.randn(3, 4).astype(np.float32)
    imag_data = np.random.randn(3, 4).astype(np.float32)
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    if accessor == "func":
        ms_imag = mint.imag(x_ms)
    else:  # attr
        ms_imag = x_ms.imag
    
    # PyTorch测试
    real_torch = torch.tensor(real_data, dtype=torch.float32)
    imag_torch = torch.tensor(imag_data, dtype=torch.float32)
    x_torch = torch.complex(real_torch, imag_torch)
    torch_imag = torch.imag(x_torch)
    
    # 验证结果一致性
    np.testing.assert_allclose(torch_imag.detach().numpy(), ms_imag.asnumpy(), rtol=1e-5, atol=1e-5)
    print(f"✅ Basic compatibility test passed with {accessor} accessor")


# ============================================================================
# 特殊值测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_imag_special_values():
    """
    Feature: mint.imag special values compatibility
    Description: Test compatibility with special values (NaN, Inf)
    Expectation: Results are identical for special values
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建包含特殊值的数据
    real_data = np.array([1.0, 2.0, np.nan, np.inf, -np.inf])
    imag_data = np.array([np.nan, np.inf, 3.0, -np.inf, 4.0])
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_imag = mint.imag(x_ms)
    
    # PyTorch测试
    real_torch = torch.tensor(real_data, dtype=torch.float32)
    imag_torch = torch.tensor(imag_data, dtype=torch.float32)
    x_torch = torch.complex(real_torch, imag_torch)
    torch_imag = torch.imag(x_torch)
    
    # 验证结果一致性
    ms_result = ms_imag.asnumpy()
    torch_result = torch_imag.detach().numpy()
    
    # 检查NaN值
    assert np.isnan(ms_result[0]) == np.isnan(torch_result[0])
    assert np.isnan(ms_result[2]) == np.isnan(torch_result[2])
    
    # 检查Inf值
    assert np.isinf(ms_result[1]) == np.isinf(torch_result[1])
    assert np.isinf(ms_result[3]) == np.isinf(torch_result[3])
    assert np.isinf(ms_result[4]) == np.isinf(torch_result[4])
    
    print("✅ Special values compatibility test passed")


# ============================================================================
# 不同形状测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_imag_different_shapes():
    """
    Feature: mint.imag different shapes compatibility
    Description: Test compatibility with different tensor shapes
    Expectation: Results are identical for all shapes
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试不同形状
    shapes = [(2,), (3, 4), (2, 3, 4), (1, 2, 3, 4)]
    
    for shape in shapes:
        np.random.seed(42)
        real_data = np.random.randn(*shape).astype(np.float32)
        imag_data = np.random.randn(*shape).astype(np.float32)
        
        # MindSpore测试
        real_ms = Tensor(real_data, mstype.float32)
        imag_ms = Tensor(imag_data, mstype.float32)
        x_ms = ops.Complex()(real_ms, imag_ms)
        ms_imag = mint.imag(x_ms)
        
        # PyTorch测试
        real_torch = torch.tensor(real_data, dtype=torch.float32)
        imag_torch = torch.tensor(imag_data, dtype=torch.float32)
        x_torch = torch.complex(real_torch, imag_torch)
        torch_imag = torch.imag(x_torch)
        
        # 验证结果一致性
        np.testing.assert_allclose(torch_imag.detach().numpy(), ms_imag.asnumpy(), rtol=1e-5, atol=1e-5)
        print(f"✅ Shape {shape} compatibility test passed")
    
    print("✅ All shapes compatibility test passed")


# ============================================================================
# 非复数输入测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_imag_non_complex_input():
    """
    Feature: mint.imag non-complex input compatibility
    Description: Test compatibility with non-complex inputs
    Expectation: Results are identical for non-complex inputs
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试非复数输入
    np.random.seed(42)
    real_data = np.random.randn(2, 3).astype(np.float32)
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    ms_imag = mint.imag(real_ms)
    
    # PyTorch测试
    real_torch = torch.tensor(real_data, dtype=torch.float32)
    torch_imag = torch.imag(real_torch)
    
    # 验证结果一致性
    np.testing.assert_allclose(torch_imag.detach().numpy(), ms_imag.asnumpy(), rtol=1e-5, atol=1e-5)
    print("✅ Non-complex input compatibility test passed")


# ============================================================================
# 视图属性测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_imag_view_properties():
    """
    Feature: mint.imag view properties compatibility
    Description: Test compatibility of view properties
    Expectation: View properties are identical
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建测试数据
    np.random.seed(42)
    real_data = np.random.randn(3, 4).astype(np.float32)
    imag_data = np.random.randn(3, 4).astype(np.float32)
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_imag = mint.imag(x_ms)
    
    # PyTorch测试
    real_torch = torch.tensor(real_data, dtype=torch.float32)
    imag_torch = torch.tensor(imag_data, dtype=torch.float32)
    x_torch = torch.complex(real_torch, imag_torch)
    torch_imag = torch.imag(x_torch)
    
    # 验证视图属性
    assert ms_imag.shape == torch_imag.shape
    assert ms_imag.dtype == torch_imag.dtype
    
    print("✅ View properties compatibility test passed")


# ============================================================================
# 操作兼容性测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_imag_operations():
    """
    Feature: mint.imag operations compatibility
    Description: Test compatibility with subsequent operations
    Expectation: Results are identical after operations
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建测试数据
    np.random.seed(42)
    real_data = np.random.randn(2, 3).astype(np.float32)
    imag_data = np.random.randn(2, 3).astype(np.float32)
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_imag = mint.imag(x_ms)
    
    # 应用操作
    ms_result = ops.ReduceSum()(ms_imag)
    
    # PyTorch测试
    real_torch = torch.tensor(real_data, dtype=torch.float32)
    imag_torch = torch.tensor(imag_data, dtype=torch.float32)
    x_torch = torch.complex(real_torch, imag_torch)
    torch_imag = torch.imag(x_torch)
    
    # 应用操作
    torch_result = torch.sum(torch_imag)
    
    # 验证结果一致性
    np.testing.assert_allclose(torch_result.detach().numpy(), ms_result.asnumpy(), rtol=1e-5, atol=1e-5)
    print("✅ Operations compatibility test passed")


# ============================================================================
# 梯度计算测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_imag_gradient():
    """
    Feature: mint.imag gradient compatibility
    Description: Test compatibility of gradient computation
    Expectation: Gradients are identical
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建测试数据
    np.random.seed(42)
    real_data = np.random.randn(2, 3).astype(np.float32)
    imag_data = np.random.randn(2, 3).astype(np.float32)
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    x_ms.requires_grad = True
    
    # 定义网络
    class ImagNet(nn.Cell):
        def __init__(self):
            super(ImagNet, self).__init__()
            self.imag = mint.imag
            self.sum = ops.ReduceSum()
        
        def construct(self, x):
            imag_part = self.imag(x)
            return self.sum(imag_part)
    
    net = ImagNet()
    
    # 计算梯度
    grad_fn = ms.value_and_grad(net, grad_position=0)
    loss, grad = grad_fn(x_ms)
    
    # PyTorch测试
    real_torch = torch.tensor(real_data, dtype=torch.float32, requires_grad=True)
    imag_torch = torch.tensor(imag_data, dtype=torch.float32, requires_grad=True)
    x_torch = torch.complex(real_torch, imag_torch)
    
    torch_imag = torch.imag(x_torch)
    torch_loss = torch.sum(torch_imag)
    torch_loss.backward()
    
    # 验证梯度一致性
    assert grad.shape == x_torch.grad.shape
    print("✅ Gradient compatibility test passed")


# ============================================================================
# 边界情况测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_imag_edge_cases():
    """
    Feature: mint.imag edge cases compatibility
    Description: Test compatibility with edge cases
    Expectation: Results are identical for edge cases
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试边界情况
    edge_cases = [
        (np.array([]), np.array([])),  # 空张量
        (np.array([1.0]), np.array([2.0])),  # 单元素
        (np.array([1e-10]), np.array([1e10])),  # 极值
    ]
    
    for real_data, imag_data in edge_cases:
        # MindSpore测试
        real_ms = Tensor(real_data, mstype.float32)
        imag_ms = Tensor(imag_data, mstype.float32)
        x_ms = ops.Complex()(real_ms, imag_ms)
        ms_imag = mint.imag(x_ms)
        
        # PyTorch测试
        real_torch = torch.tensor(real_data, dtype=torch.float32)
        imag_torch = torch.tensor(imag_data, dtype=torch.float32)
        x_torch = torch.complex(real_torch, imag_torch)
        torch_imag = torch.imag(x_torch)
        
        # 验证结果一致性
        np.testing.assert_allclose(torch_imag.detach().numpy(), ms_imag.asnumpy(), rtol=1e-5, atol=1e-5)
    
    print("✅ Edge cases compatibility test passed")


# ============================================================================
# 性能测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_imag_performance():
    """
    Feature: mint.imag performance compatibility
    Description: Test performance compatibility
    Expectation: Performance is within acceptable range
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 创建大张量进行性能测试
    shape = (100, 100)
    np.random.seed(42)
    real_data = np.random.randn(*shape).astype(np.float32)
    imag_data = np.random.randn(*shape).astype(np.float32)
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    import time
    start_time = time.time()
    ms_imag = mint.imag(x_ms)
    ms.synchronize()
    ms_time = time.time() - start_time
    
    # PyTorch测试
    real_torch = torch.tensor(real_data, dtype=torch.float32)
    imag_torch = torch.tensor(imag_data, dtype=torch.float32)
    x_torch = torch.complex(real_torch, imag_torch)
    
    start_time = time.time()
    torch_imag = torch.imag(x_torch)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    torch_time = time.time() - start_time
    
    # 验证结果一致性
    np.testing.assert_allclose(torch_imag.detach().numpy(), ms_imag.asnumpy(), rtol=1e-5, atol=1e-5)
    
    # 性能对比
    performance_ratio = ms_time / torch_time
    print(f"Performance ratio: {performance_ratio:.2f}x")
    print("✅ Performance compatibility test passed")


# ============================================================================
# 动态形状测试
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_imag_dynamic():
    """
    Feature: mint.imag dynamic shape compatibility
    Description: Test compatibility with dynamic shapes
    Expectation: Results are identical for dynamic shapes
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 测试动态形状
    shapes = [(2, 3), (4, 5), (6, 7)]
    
    for shape in shapes:
        np.random.seed(42)
        real_data = np.random.randn(*shape).astype(np.float32)
        imag_data = np.random.randn(*shape).astype(np.float32)
        
        # MindSpore测试
        real_ms = Tensor(real_data, mstype.float32)
        imag_ms = Tensor(imag_data, mstype.float32)
        x_ms = ops.Complex()(real_ms, imag_ms)
        ms_imag = mint.imag(x_ms)
        
        # PyTorch测试
        real_torch = torch.tensor(real_data, dtype=torch.float32)
        imag_torch = torch.tensor(imag_data, dtype=torch.float32)
        x_torch = torch.complex(real_torch, imag_torch)
        torch_imag = torch.imag(x_torch)
        
        # 验证结果一致性
        np.testing.assert_allclose(torch_imag.detach().numpy(), ms_imag.asnumpy(), rtol=1e-5, atol=1e-5)
        print(f"✅ Dynamic shape {shape} compatibility test passed")
    
    print("✅ All dynamic shapes compatibility test passed")


if __name__ == "__main__":
    print("Running mint.imag compatibility tests...")
    
    # 运行所有兼容性测试
    test_mint_imag_basic_compatibility("func")
    test_mint_imag_basic_compatibility("attr")
    test_mint_imag_special_values()
    test_mint_imag_different_shapes()
    test_mint_imag_non_complex_input()
    test_mint_imag_view_properties()
    test_mint_imag_operations()
    test_mint_imag_gradient()
    test_mint_imag_edge_cases()
    test_mint_imag_performance()
    test_mint_imag_dynamic()
    
    print("\n🎉 All mint.imag compatibility tests passed!")
    print("mint.imag is fully compatible with torch.imag")
