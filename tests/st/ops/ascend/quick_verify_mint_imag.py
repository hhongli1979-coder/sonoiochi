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
mint.imag 快速验证脚本
轻量级验证脚本，用于快速验证 mint.imag 的基本功能
适合开发过程中的快速反馈
"""
import numpy as np
import mindspore as ms
import mindspore.context as context
import mindspore.ops as ops
from mindspore import Tensor, mint
from mindspore.common import dtype as mstype
import time


def print_header():
    """打印测试头部信息"""
    print("=" * 80)
    print("🧪 mint.imag 快速验证测试")
    print("=" * 80)
    print("测试目标: 验证 mint.imag 的基本功能")
    print("测试模式: PyNative模式")
    print("设备目标: Ascend")
    print("=" * 80)


def test_basic_functionality():
    """测试基本功能"""
    print("\n📋 测试1: 基本功能验证")
    
    # 创建测试数据
    real_data = np.array([1.0, 2.0, 3.0])
    imag_data = np.array([4.0, 5.0, 6.0])
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    # 测试函数调用
    ms_imag_func = mint.imag(x_ms)
    # 测试属性调用
    ms_imag_attr = x_ms.imag
    
    # 验证结果
    expected_imag = np.array([4.0, 5.0, 6.0])
    
    try:
        np.testing.assert_allclose(ms_imag_func.asnumpy(), expected_imag, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ms_imag_attr.asnumpy(), expected_imag, rtol=1e-5, atol=1e-5)
        print("✅ 基本功能测试通过")
        print(f"   函数调用结果: {ms_imag_func.asnumpy()}")
        print(f"   属性调用结果: {ms_imag_attr.asnumpy()}")
        return True
    except AssertionError as e:
        print(f"❌ 基本功能测试失败: {e}")
        return False


def test_special_values():
    """测试特殊值处理"""
    print("\n📋 测试2: 特殊值处理验证")
    
    # 创建包含特殊值的数据
    real_data = np.array([1.0, 2.0, np.nan, np.inf, -np.inf])
    imag_data = np.array([np.nan, np.inf, 3.0, -np.inf, 4.0])
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_imag = mint.imag(x_ms)
    
    # 验证结果
    ms_result = ms_imag.asnumpy()
    
    try:
        # 检查NaN值
        assert np.isnan(ms_result[0])  # imag_data[0] = np.nan
        assert not np.isnan(ms_result[2])  # imag_data[2] = 3.0
        
        # 检查Inf值
        assert np.isinf(ms_result[1])  # imag_data[1] = np.inf
        assert np.isinf(ms_result[3])  # imag_data[3] = -np.inf
        
        print("✅ 特殊值处理测试通过")
        print(f"   结果: {ms_result}")
        return True
    except AssertionError as e:
        print(f"❌ 特殊值处理测试失败: {e}")
        return False


def test_different_shapes():
    """测试不同形状"""
    print("\n📋 测试3: 不同形状验证")
    
    # 测试不同形状
    shapes = [(2,), (3, 4), (2, 3, 4)]
    
    for shape in shapes:
        # 创建测试数据
        size = np.prod(shape)
        real_data = np.random.randn(size).reshape(shape).astype(np.float32)
        imag_data = np.random.randn(size).reshape(shape).astype(np.float32)
        
        # MindSpore测试
        real_ms = Tensor(real_data, mstype.float32)
        imag_ms = Tensor(imag_data, mstype.float32)
        x_ms = ops.Complex()(real_ms, imag_ms)
        ms_imag = mint.imag(x_ms)
        
        try:
            # 验证结果
            np.testing.assert_allclose(ms_imag.asnumpy(), imag_data, rtol=1e-5, atol=1e-5)
            assert ms_imag.shape == shape
            print(f"   ✅ 形状 {shape} 测试通过")
        except AssertionError as e:
            print(f"   ❌ 形状 {shape} 测试失败: {e}")
            return False
    
    print("✅ 所有形状测试通过")
    return True


def test_non_complex_input():
    """测试非复数输入"""
    print("\n📋 测试4: 非复数输入验证")
    
    # 测试非复数输入
    real_data = np.random.randn(2, 3).astype(np.float32)
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    ms_imag = mint.imag(real_ms)
    
    try:
        # 验证结果
        expected_imag = np.zeros_like(real_data)
        np.testing.assert_allclose(ms_imag.asnumpy(), expected_imag, rtol=1e-5, atol=1e-5)
        print("✅ 非复数输入测试通过")
        print(f"   结果形状: {ms_imag.shape}")
        return True
    except AssertionError as e:
        print(f"❌ 非复数输入测试失败: {e}")
        return False


def test_view_properties():
    """测试视图属性"""
    print("\n📋 测试5: 视图属性验证")
    
    # 创建测试数据
    real_data = np.random.randn(3, 4).astype(np.float32)
    imag_data = np.random.randn(3, 4).astype(np.float32)
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    ms_imag = mint.imag(x_ms)
    
    try:
        # 验证视图属性
        assert ms_imag.shape == (3, 4)
        assert ms_imag.dtype == mstype.float32
        
        # 验证数据一致性
        np.testing.assert_allclose(ms_imag.asnumpy(), imag_data, rtol=1e-5, atol=1e-5)
        
        print("✅ 视图属性测试通过")
        print(f"   形状: {ms_imag.shape}")
        print(f"   数据类型: {ms_imag.dtype}")
        return True
    except AssertionError as e:
        print(f"❌ 视图属性测试失败: {e}")
        return False


def test_performance():
    """测试性能"""
    print("\n📋 测试6: 性能验证")
    
    # 创建大张量进行性能测试
    shape = (100, 100)
    np.random.seed(42)
    real_data = np.random.randn(*shape).astype(np.float32)
    imag_data = np.random.randn(*shape).astype(np.float32)
    
    # MindSpore测试
    real_ms = Tensor(real_data, mstype.float32)
    imag_ms = Tensor(imag_data, mstype.float32)
    x_ms = ops.Complex()(real_ms, imag_ms)
    
    # 预热
    for _ in range(5):
        _ = mint.imag(x_ms)
    
    # 性能测试
    start_time = time.time()
    for _ in range(100):
        ms_imag = mint.imag(x_ms)
    ms.synchronize()
    total_time = time.time() - start_time
    
    # 验证结果
    try:
        np.testing.assert_allclose(ms_imag.asnumpy(), imag_data, rtol=1e-5, atol=1e-5)
        
        avg_time = total_time / 100
        print("✅ 性能测试通过")
        print(f"   平均执行时间: {avg_time:.6f} 秒")
        print(f"   张量形状: {shape}")
        print(f"   总执行时间: {total_time:.4f} 秒 (100次)")
        return True
    except AssertionError as e:
        print(f"❌ 性能测试失败: {e}")
        return False


def main():
    """主函数"""
    print_header()
    
    # 设置环境
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    # 运行测试
    tests = [
        ("基本功能", test_basic_functionality),
        ("特殊值处理", test_special_values),
        ("不同形状", test_different_shapes),
        ("非复数输入", test_non_complex_input),
        ("视图属性", test_view_properties),
        ("性能", test_performance),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {test_name} 测试异常: {e}")
    
    # 输出结果
    print("\n" + "=" * 80)
    print("📊 测试结果汇总")
    print("=" * 80)
    print(f"总测试数: {total}")
    print(f"通过测试: {passed}")
    print(f"失败测试: {total - passed}")
    print(f"通过率: {passed/total*100:.1f}%")
    
    if passed == total:
        print("\n🎉 所有测试通过！mint.imag 基本功能正常")
        print("✅ 可以继续使用或进行更详细的测试")
    else:
        print(f"\n⚠️  有 {total - passed} 个测试失败，请检查实现")
        print("❌ 建议修复问题后重新测试")
    
    print("=" * 80)


if __name__ == "__main__":
    main()
