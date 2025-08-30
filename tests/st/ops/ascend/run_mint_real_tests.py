#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mint.real 测试运行脚本
用于快速运行和验证 mint.real 接口的兼容性测试
"""

import sys
import os
import time
import subprocess
from pathlib import Path

def print_header():
    """打印测试头部信息"""
    print("=" * 80)
    print("🧪 mint.real 接口兼容性测试")
    print("=" * 80)
    print("验证 MindSpore mint.real 与 PyTorch torch.real 的完全兼容性")
    print("=" * 80)

def check_environment():
    """检查测试环境"""
    print("🔍 检查测试环境...")
    
    # 检查 Python 版本
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 7):
        print("❌ 需要 Python 3.7+ 版本")
        return False
    print(f"✅ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # 检查必要的包
    required_packages = ['numpy', 'pytest', 'mindspore', 'torch']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} 已安装")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package} 未安装")
    
    if missing_packages:
        print(f"\n⚠️  缺少必要的包: {', '.join(missing_packages)}")
        print("请安装缺少的包后重试")
        return False
    
    # 检查 MindSpore 上下文
    try:
        import mindspore.context as context
        context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
        print("✅ MindSpore Ascend 环境配置成功")
    except Exception as e:
        print(f"⚠️  MindSpore Ascend 环境配置失败: {e}")
        print("测试可能无法在 Ascend 设备上运行")
    
    return True

def run_test_file(test_file):
    """运行指定的测试文件"""
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return False
    
    print(f"\n🚀 运行测试文件: {test_file}")
    print("-" * 50)
    
    try:
        start_time = time.time()
        
        # 运行测试文件
        result = subprocess.run([sys.executable, test_file], 
                              capture_output=True, text=True, timeout=300)
        
        end_time = time.time()
        duration = end_time - start_time
        
        # 输出结果
        if result.stdout:
            print("📤 标准输出:")
            print(result.stdout)
        
        if result.stderr:
            print("⚠️  错误输出:")
            print(result.stderr)
        
        if result.returncode == 0:
            print(f"✅ 测试通过 (耗时: {duration:.2f}秒)")
            return True
        else:
            print(f"❌ 测试失败 (返回码: {result.returncode})")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 测试超时 (超过5分钟)")
        return False
    except Exception as e:
        print(f"❌ 运行测试时发生错误: {e}")
        return False

def run_pytest(test_file):
    """使用 pytest 运行测试"""
    print(f"\n🧪 使用 pytest 运行测试: {test_file}")
    print("-" * 50)
    
    try:
        start_time = time.time()
        
        # 运行 pytest
        result = subprocess.run([sys.executable, "-m", "pytest", test_file, "-v"], 
                              capture_output=True, text=True, timeout=300)
        
        end_time = time.time()
        duration = end_time - start_time
        
        # 输出结果
        if result.stdout:
            print("📤 测试输出:")
            print(result.stdout)
        
        if result.stderr:
            print("⚠️  错误输出:")
            print(result.stderr)
        
        if result.returncode == 0:
            print(f"✅ pytest 测试通过 (耗时: {duration:.2f}秒)")
            return True
        else:
            print(f"❌ pytest 测试失败 (返回码: {result.returncode})")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ pytest 测试超时 (超过5分钟)")
        return False
    except Exception as e:
        print(f"❌ 运行 pytest 测试时发生错误: {e}")
        return False

def main():
    """主函数"""
    print_header()
    
    # 检查环境
    if not check_environment():
        print("\n❌ 环境检查失败，无法继续测试")
        sys.exit(1)
    
    # 测试文件列表
    test_files = [
        "test_mint_real_compatibility.py",
        "test_mint_real.py",
        "test_mint_real_cpu_checklist.py",
        "test_mint_real_graph_mode_limitations.py"
    ]
    
    # 统计结果
    total_tests = 0
    passed_tests = 0
    
    print(f"\n📋 发现 {len(test_files)} 个测试文件")
    
    # 运行测试
    for test_file in test_files:
        if os.path.exists(test_file):
            total_tests += 1
            
            # 直接运行测试文件
            if run_test_file(test_file):
                passed_tests += 1
            
            # 使用 pytest 运行
            if run_pytest(test_file):
                passed_tests += 1
            
            print("\n" + "="*80)
        else:
            print(f"⚠️  跳过不存在的测试文件: {test_file}")
    
    # 输出总结
    print("\n" + "="*80)
    print("📊 测试总结")
    print("="*80)
    print(f"总测试文件数: {total_tests}")
    print(f"成功运行数: {passed_tests}")
    print(f"成功率: {passed_tests/(total_tests*2)*100:.1f}%" if total_tests > 0 else "成功率: 0%")
    
    if passed_tests == total_tests * 2:
        print("\n🎉 所有测试都成功通过！")
        print("mint.real 接口与 torch.real 完全兼容")
        sys.exit(0)
    else:
        print("\n⚠️  部分测试失败，请检查错误信息")
        sys.exit(1)

if __name__ == "__main__":
    main()
