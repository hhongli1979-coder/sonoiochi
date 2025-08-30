#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mint.real 快速验证脚本
用于快速验证 mint.real 接口的基本功能
"""

import numpy as np
import mindspore as ms
import mindspore.context as context
import mindspore.ops as ops
from mindspore import Tensor, mint
from mindspore.common import dtype as mstype
import torch

def setup_context():
    """设置 MindSpore 上下文"""
    try:
        context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
        print("✅ MindSpore Ascend 环境配置成功")
        return True
    except Exception as e:
        print(f"⚠️  MindSpore Ascend 环境配置失败: {e}")
        print("尝试使用 CPU 环境...")
        try:
            context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
            print("✅ MindSpore CPU 环境配置成功")
            return True
        except Exception as e2:
            print(f"❌ MindSpore 环境配置完全失败: {e2}")
            return False

def quick_test_basic_functionality():
    """快速测试基本功能"""
    print("\n🧪 测试基本功能...")
    
    # 简单复数测试
    real_data = [1.0, 2.0, 3.0]
    imag_data = [4.0, 5.0, 6.0]
    
    try:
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
        
        if np.allclose(ms_real_np, torch_real_np, rtol=1e-5, atol=1e-5):
            print("✅ 基本功能测试通过")
            print(f"   MindSpore 输出: {ms_real_np}")
            print(f"   PyTorch 输出: {torch_real_np}")
            return True
        else:
            print("❌ 基本功能测试失败")
            print(f"   MindSpore 输出: {ms_real_np}")
            print(f"   PyTorch 输出: {torch_real_np}")
            return False
            
    except Exception as e:
        print(f"❌ 基本功能测试出错: {e}")
        return False

def quick_test_special_values():
    """快速测试特殊值处理"""
    print("\n🧪 测试特殊值处理...")
    
    try:
        # 测试 NaN 和 Inf
        real_data = [np.nan, np.inf, -np.inf, 1.0]
        imag_data = [1.0, 2.0, 3.0, np.nan]
        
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
        
        # 比较特殊值
        ms_real_np = ms_real.asnumpy()
        torch_real_np = torch_real.detach().numpy()
        
        # 检查 NaN 一致性
        nan_consistent = np.array_equal(np.isnan(ms_real_np), np.isnan(torch_real_np))
        
        # 检查 Inf 一致性
        inf_consistent = np.array_equal(np.isinf(ms_real_np), np.isinf(torch_real_np))
        
        if nan_consistent and inf_consistent:
            print("✅ 特殊值处理测试通过")
            print(f"   NaN 一致性: {nan_consistent}")
            print(f"   Inf 一致性: {inf_consistent}")
            return True
        else:
            print("❌ 特殊值处理测试失败")
            print(f"   NaN 一致性: {nan_consistent}")
            print(f"   Inf 一致性: {inf_consistent}")
            return False
            
    except Exception as e:
        print(f"❌ 特殊值处理测试出错: {e}")
        return False

def quick_test_different_shapes():
    """快速测试不同形状"""
    print("\n🧪 测试不同形状...")
    
    try:
        shapes = [(5,), (3, 4), (2, 3, 4)]
        all_passed = True
        
        for shape in shapes:
            # 生成随机数据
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
            
            # 比较
            if ms_real.shape == torch_real.shape:
                print(f"   ✅ 形状 {shape}: 通过")
            else:
                print(f"   ❌ 形状 {shape}: 失败")
                all_passed = False
        
        if all_passed:
            print("✅ 不同形状测试通过")
            return True
        else:
            print("❌ 不同形状测试失败")
            return False
            
    except Exception as e:
        print(f"❌ 不同形状测试出错: {e}")
        return False

def quick_test_non_complex_input():
    """快速测试非复数输入"""
    print("\n🧪 测试非复数输入...")
    
    try:
        # 实数张量测试
        data = [1.25, -2.5, 3.0, 4.75]
        
        # MindSpore
        x_ms = Tensor(data, mstype.float32)
        ms_real = mint.real(x_ms)
        
        # PyTorch
        x_torch = torch.tensor(data, dtype=torch.float32)
        torch_real = torch.real(x_torch)
        
        # 比较
        ms_real_np = ms_real.asnumpy()
        torch_real_np = torch_real.detach().numpy()
        
        if np.allclose(ms_real_np, torch_real_np, rtol=1e-5, atol=1e-5):
            print("✅ 非复数输入测试通过")
            print(f"   输入: {data}")
            print(f"   输出: {ms_real_np}")
            return True
        else:
            print("❌ 非复数输入测试失败")
            return False
            
    except Exception as e:
        print(f"❌ 非复数输入测试出错: {e}")
        return False

def quick_test_view_properties():
    """快速测试视图属性"""
    print("\n🧪 测试视图属性...")
    
    try:
        # 创建复数张量
        real_data = np.random.randn(2, 3).astype(np.float32)
        imag_data = np.random.randn(2, 3).astype(np.float32)
        
        real_ms = Tensor(real_data, mstype.float32)
        imag_ms = Tensor(imag_data, mstype.float32)
        x_ms = ops.Complex()(real_ms, imag_ms)
        
        # 提取实部
        ms_real = mint.real(x_ms)
        
        # 检查属性
        shape_correct = ms_real.shape == real_data.shape
        dtype_correct = ms_real.dtype == mstype.float32
        view_correct = not ms_real.is_contiguous()
        
        if shape_correct and dtype_correct and view_correct:
            print("✅ 视图属性测试通过")
            print(f"   形状正确: {shape_correct}")
            print(f"   数据类型正确: {dtype_correct}")
            print(f"   视图属性正确: {view_correct}")
            return True
        else:
            print("❌ 视图属性测试失败")
            print(f"   形状正确: {shape_correct}")
            print(f"   数据类型正确: {dtype_correct}")
            print(f"   视图属性正确: {view_correct}")
            return False
            
    except Exception as e:
        print(f"❌ 视图属性测试出错: {e}")
        return False

def main():
    """主函数"""
    print("=" * 80)
    print("🚀 mint.real 快速验证")
    print("=" * 80)
    print("快速验证 mint.real 接口的基本功能")
    print("=" * 80)
    
    # 设置环境
    if not setup_context():
        print("❌ 环境设置失败，无法继续测试")
        return
    
    # 运行快速测试
    tests = [
        ("基本功能", quick_test_basic_functionality),
        ("特殊值处理", quick_test_special_values),
        ("不同形状", quick_test_different_shapes),
        ("非复数输入", quick_test_non_complex_input),
        ("视图属性", quick_test_view_properties),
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
    print("📊 快速验证结果")
    print("=" * 80)
    print(f"总测试数: {total}")
    print(f"通过数: {passed}")
    print(f"失败数: {total - passed}")
    print(f"成功率: {passed/total*100:.1f}%")
    
    if passed == total:
        print("\n🎉 所有快速测试都通过！")
        print("mint.real 接口基本功能正常")
    else:
        print(f"\n⚠️  {total - passed} 个测试失败")
        print("请检查失败原因或运行完整测试套件")
    
    print("=" * 80)

if __name__ == "__main__":
    main()
