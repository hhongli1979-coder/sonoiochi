#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CPU算子转测checklist测试运行脚本
专门用于运行 mint.real 的CPU算子转测checklist测试
"""

import sys
import os
import time
import subprocess
from pathlib import Path

def print_header():
    """打印测试头部信息"""
    print("=" * 80)
    print("🧪 mint.real CPU算子转测checklist测试")
    print("=" * 80)
    print("根据CPU算子转测checklist要求验证mint.real算子")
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

def run_cpu_checklist_test():
    """运行CPU算子转测checklist测试"""
    test_file = "test_mint_real_cpu_checklist.py"
    
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return False
    
    print(f"\n🚀 运行CPU算子转测checklist测试: {test_file}")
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
            print(f"✅ CPU算子转测checklist测试通过 (耗时: {duration:.2f}秒)")
            return True
        else:
            print(f"❌ CPU算子转测checklist测试失败 (返回码: {result.returncode})")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 测试超时 (超过5分钟)")
        return False
    except Exception as e:
        print(f"❌ 运行测试时发生错误: {e}")
        return False

def run_graph_mode_limitation_test():
    """运行图模式限制测试"""
    test_file = "test_mint_real_graph_mode_limitations.py"
    
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return False
    
    print(f"\n🚀 运行图模式限制测试: {test_file}")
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
            print(f"✅ 图模式限制测试通过 (耗时: {duration:.2f}秒)")
            return True
        else:
            print(f"❌ 图模式限制测试失败 (返回码: {result.returncode})")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 测试超时 (超过5分钟)")
        return False
    except Exception as e:
        print(f"❌ 运行测试时发生错误: {e}")
        return False

def run_pytest_tests():
    """使用pytest运行测试"""
    print("\n🧪 使用pytest运行CPU算子转测checklist测试")
    print("-" * 50)
    
    try:
        start_time = time.time()
        
        # 运行pytest测试
        result = subprocess.run([sys.executable, "-m", "pytest", 
                               "test_mint_real_cpu_checklist.py", "-v"], 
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
            print(f"✅ pytest测试通过 (耗时: {duration:.2f}秒)")
            return True
        else:
            print(f"❌ pytest测试失败 (返回码: {result.returncode})")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ pytest测试超时 (超过5分钟)")
        return False
    except Exception as e:
        print(f"❌ 运行pytest测试时发生错误: {e}")
        return False

def main():
    """主函数"""
    print_header()
    
    # 检查环境
    if not check_environment():
        print("\n❌ 环境检查失败，无法继续测试")
        sys.exit(1)
    
    # 统计结果
    total_tests = 0
    passed_tests = 0
    
    print(f"\n📋 开始CPU算子转测checklist测试")
    
    # 运行CPU算子转测checklist测试
    total_tests += 1
    if run_cpu_checklist_test():
        passed_tests += 1
    
    # 运行图模式限制测试
    total_tests += 1
    if run_graph_mode_limitation_test():
        passed_tests += 1
    
    # 运行pytest测试
    total_tests += 1
    if run_pytest_tests():
        passed_tests += 1
    
    # 输出总结
    print("\n" + "="*80)
    print("📊 CPU算子转测checklist测试总结")
    print("="*80)
    print(f"总测试数: {total_tests}")
    print(f"通过数: {passed_tests}")
    print(f"失败数: {total_tests - passed_tests}")
    print(f"成功率: {passed_tests/total_tests*100:.1f}%")
    
    if passed_tests == total_tests:
        print("\n🎉 所有CPU算子转测checklist测试都成功通过！")
        print("mint.real算子满足CPU算子转测要求")
        print("✅ 基础功能测试通过")
        print("✅ 数据类型测试通过")
        print("✅ 张量形状测试通过")
        print("✅ 特殊值测试通过")
        print("✅ 边界值测试通过")
        print("✅ 非复数输入测试通过")
        print("✅ 视图属性测试通过")
        print("✅ 操作兼容性测试通过")
        print("✅ 梯度计算测试通过")
        print("✅ 性能测试通过")
        print("✅ 动态形状测试通过")
        print("✅ 错误处理测试通过")
        print("✅ 图模式限制测试通过")
        print("✅ 批处理测试通过")
        print("✅ Torch兼容性测试通过")
        sys.exit(0)
    else:
        print(f"\n⚠️  {total_tests - passed_tests} 个测试失败")
        print("请检查失败原因，确保mint.real算子满足CPU算子转测要求")
        sys.exit(1)

if __name__ == "__main__":
    main()
