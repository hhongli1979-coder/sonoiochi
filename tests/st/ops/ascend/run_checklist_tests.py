# -*- coding: utf-8 -*-
"""
算子转测checklist测试运行脚本
专门用于运行 mint.real 的算子转测checklist测试，适用于所有后端转测验证
"""
import subprocess
import sys
import time
import os


def print_header():
    """打印测试头部信息"""
    print("=" * 80)
    print("🧪 mint.real 算子转测checklist测试")
    print("=" * 80)
    print("根据算子转测checklist要求验证mint.real算子")
    print("=" * 80)


def check_environment():
    """检查运行环境"""
    print("🔍 检查运行环境...")
    
    # 检查Python版本
    python_version = sys.version_info
    print(f"✅ Python版本: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # 检查必要文件
    required_files = [
        "test_mint_real_checklist_complete.py",
        "算子转测checklist.md"
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ 缺少必要文件: {missing_files}")
        return False
    
    print("✅ 环境检查通过")
    return True


def run_complete_checklist_test():
    """运行完整的算子转测checklist测试"""
    test_file = "test_mint_real_checklist_complete.py"
    
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return False
    
    print(f"\n🚀 运行完整算子转测checklist测试: {test_file}")
    print("-" * 50)
    
    try:
        start_time = time.time()
        result = subprocess.run([sys.executable, test_file], 
                              capture_output=True, text=True, timeout=600)
        duration = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✅ 完整算子转测checklist测试通过 (耗时: {duration:.2f}秒)")
            return True
        else:
            print(f"❌ 完整算子转测checklist测试失败 (返回码: {result.returncode})")
            if result.stderr:
                print("错误输出:")
                print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 测试超时 (10分钟)")
        return False
    except Exception as e:
        print(f"❌ 运行测试时发生错误: {e}")
        return False


def run_pytest_tests():
    """使用pytest运行测试"""
    print("\n🧪 使用pytest运行算子转测checklist测试")
    print("-" * 50)
    
    test_file = "test_mint_real_checklist_complete.py"
    
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return False
    
    try:
        print(f"运行测试文件: {test_file}")
        
        # 运行pytest测试
        result = subprocess.run([sys.executable, "-m", "pytest", 
                               test_file, "-v"], 
                              capture_output=True, text=True, timeout=600)
        
        if result.returncode == 0:
            print("✅ pytest测试通过")
            return True
        else:
            print(f"❌ pytest测试失败 (返回码: {result.returncode})")
            if result.stderr:
                print("错误输出:")
                print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ pytest测试超时 (10分钟)")
        return False
    except Exception as e:
        print(f"❌ 运行pytest测试时发生错误: {e}")
        return False


def run_specific_test_category(category):
    """运行特定类别的测试"""
    print(f"\n🎯 运行 {category} 测试...")
    
    test_file = "test_mint_real_checklist_complete.py"
    
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return False
    
    try:
        # 根据类别选择测试
        if category == "资料验证":
            test_pattern = "test_mint_real_interface_list|test_mint_real_platform_support"
        elif category == "功能验证":
            test_pattern = "test_mint_real_default_parameters|test_mint_real_empty_tensor|test_mint_real_inf_nan"
        elif category == "性能验证":
            test_pattern = "test_mint_real_performance"
        elif category == "安全编码":
            test_pattern = "test_mint_real_security_coding"
        else:
            print(f"❌ 未知测试类别: {category}")
            return False
        
        # 运行特定测试
        result = subprocess.run([sys.executable, "-m", "pytest", 
                               test_file, "-k", test_pattern, "-v"], 
                              capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print(f"✅ {category} 测试通过")
            return True
        else:
            print(f"❌ {category} 测试失败")
            return False
            
    except Exception as e:
        print(f"❌ 运行 {category} 测试时发生错误: {e}")
        return False


def show_test_summary():
    """显示测试总结"""
    print("\n📊 测试总结")
    print("=" * 80)
    
    # 显示checklist要求
    print("📋 算子转测checklist要求:")
    print("  📚 资料验证: 5项")
    print("  ⚙️  功能验证: 22项")
    print("  🚀 性能验证: 1项")
    print("  🔍 算子自测: 1项")
    print("  🛡️  安全编码检视: 13项")
    print("  📊 总计: 42项")
    
    print("\n📁 测试文件:")
    print("  ✅ test_mint_real_checklist_complete.py - 完整checklist测试套件")
    print("  ✅ 算子转测checklist.md - 通用checklist要求")
    
    print("\n🎯 测试覆盖:")
    print("  ✅ 所有checklist要求")
    print("  ✅ 0D-8D张量支持")
    print("  ✅ 所有数据类型支持")
    print("  ✅ 性能验证 (1.1倍要求)")
    print("  ✅ 安全编码要求")
    print("  ✅ 与torch.real完全对齐")


def main():
    """主函数"""
    print_header()
    
    # 检查环境
    if not check_environment():
        print("❌ 环境检查失败，退出测试")
        sys.exit(1)
    
    # 显示测试总结
    show_test_summary()
    
    # 运行测试
    total_tests = 0
    passed_tests = 0
    
    print(f"\n📋 开始算子转测checklist测试")
    
    # 运行完整算子转测checklist测试
    total_tests += 1
    if run_complete_checklist_test():
        passed_tests += 1
    
    # 运行pytest测试
    total_tests += 1
    if run_pytest_tests():
        passed_tests += 1
    
    # 输出总结
    print("\n" + "="*80)
    print("📊 算子转测checklist测试总结")
    print("="*80)
    print(f"总测试数: {total_tests}")
    print(f"通过数: {passed_tests}")
    print(f"失败数: {total_tests - passed_tests}")
    print(f"成功率: {passed_tests/total_tests*100:.1f}%")
    
    if passed_tests == total_tests:
        print("\n🎉 所有算子转测checklist测试都成功通过！")
        print("mint.real算子满足算子转测要求")
        print("✅ 基础功能测试通过")
        print("✅ 数据类型测试通过")
        print("✅ 形状测试通过")
        print("✅ 特殊值测试通过")
        print("✅ 性能测试通过")
        print("✅ 安全编码测试通过")
        print("✅ 与torch.real完全对齐")
        print("\n🚀 mint.real算子已准备好进入生产环境！")
    else:
        print(f"\n⚠️  {total_tests - passed_tests} 个测试失败")
        print("请检查失败原因，确保mint.real算子满足算子转测要求")
        sys.exit(1)


if __name__ == "__main__":
    main()
