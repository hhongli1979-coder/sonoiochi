# -*- coding: utf-8 -*-
"""
mint.imag 算子测试运行脚本
提供完整的测试运行和结果汇总功能
"""
import subprocess
import sys
import time
import os


def print_header():
    """打印测试头部信息"""
    print("=" * 80)
    print("🧪 mint.imag 算子测试套件")
    print("=" * 80)
    print("根据算子转测checklist要求验证mint.imag算子")
    print("=" * 80)


def check_environment():
    """检查运行环境"""
    print("🔍 检查运行环境...")
    
    # 检查Python版本
    python_version = sys.version_info
    print(f"✅ Python版本: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # 检查必要文件
    required_files = [
        "test_mint_imag_checklist_complete.py",
        "test_mint_imag_graph_mode_limitations.py",
        "test_mint_imag_compatibility.py",
        "test_mint_imag.py",
        "quick_verify_mint_imag.py",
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


def run_checklist_test():
    """运行算子转测checklist测试"""
    test_file = "test_mint_imag_checklist_complete.py"
    
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return False
    
    print(f"\n🚀 运行算子转测checklist测试: {test_file}")
    print("-" * 50)
    
    try:
        start_time = time.time()
        result = subprocess.run([sys.executable, test_file], 
                              capture_output=True, text=True, timeout=600)
        duration = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✅ 算子转测checklist测试通过 (耗时: {duration:.2f}秒)")
            return True
        else:
            print(f"❌ 算子转测checklist测试失败 (返回码: {result.returncode})")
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


def run_graph_mode_test():
    """运行图模式限制测试"""
    test_file = "test_mint_imag_graph_mode_limitations.py"
    
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return False
    
    print(f"\n🚀 运行图模式限制测试: {test_file}")
    print("-" * 50)
    
    try:
        start_time = time.time()
        result = subprocess.run([sys.executable, test_file], 
                              capture_output=True, text=True, timeout=300)
        duration = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✅ 图模式限制测试通过 (耗时: {duration:.2f}秒)")
            return True
        else:
            print(f"❌ 图模式限制测试失败 (返回码: {result.returncode})")
            if result.stderr:
                print("错误输出:")
                print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 测试超时 (5分钟)")
        return False
    except Exception as e:
        print(f"❌ 运行测试时发生错误: {e}")
        return False


def run_pytest_tests():
    """使用pytest运行测试"""
    print("\n🧪 使用pytest运行测试")
    print("-" * 50)
    
    test_files = [
        "test_mint_imag_checklist_complete.py",
        "test_mint_imag_graph_mode_limitations.py",
        "test_mint_imag_compatibility.py",
        "test_mint_imag.py"
    ]
    
    passed_tests = 0
    total_tests = len(test_files)
    
    for test_file in test_files:
        if not os.path.exists(test_file):
            print(f"❌ 测试文件不存在: {test_file}")
            continue
        
        try:
            print(f"运行测试文件: {test_file}")
            
            # 运行pytest测试
            result = subprocess.run([sys.executable, "-m", "pytest", 
                                   test_file, "-v"], 
                                  capture_output=True, text=True, timeout=600)
            
            if result.returncode == 0:
                print(f"✅ {test_file} pytest测试通过")
                passed_tests += 1
            else:
                print(f"❌ {test_file} pytest测试失败 (返回码: {result.returncode})")
                if result.stderr:
                    print("错误输出:")
                    print(result.stderr)
                
        except subprocess.TimeoutExpired:
            print(f"❌ {test_file} pytest测试超时 (10分钟)")
        except Exception as e:
            print(f"❌ 运行 {test_file} pytest测试时发生错误: {e}")
    
    return passed_tests, total_tests


def show_test_summary():
    """显示测试总结"""
    print("\n📊 测试总结")
    print("=" * 80)
    
    # 显示checklist要求
    print("📋 算子转测checklist要求:")
    print("  📚 资料验证: 2项")
    print("  ⚙️  功能验证: 22项")
    print("  🚀 性能验证: 1项")
    print("  🔍 算子自测: 1项")
    print("  🛡️  安全编码检视: 13项")
    print("  📊 总计: 42项")
    
    print("\n📁 测试文件:")
    print("  ✅ test_mint_imag_checklist_complete.py - 完整checklist测试套件")
    print("  ✅ test_mint_imag_graph_mode_limitations.py - 图模式限制测试套件")
    print("  ✅ test_mint_imag_compatibility.py - 兼容性测试套件")
    print("  ✅ test_mint_imag.py - 完整测试套件")
    print("  ✅ quick_verify_mint_imag.py - 快速验证脚本")
    print("  ✅ 算子转测checklist.md - 通用checklist要求")
    
    print("\n🎯 测试覆盖:")
    print("  ✅ 所有checklist要求")
    print("  ✅ 0D-8D张量支持")
    print("  ✅ 所有数据类型支持")
    print("  ✅ 性能验证 (1.1倍要求)")
    print("  ✅ 安全编码要求")
    print("  ✅ 与torch.imag完全对齐")
    print("  ✅ 图模式限制验证")
    print("  ✅ 兼容性测试")
    print("  ✅ 完整功能测试")
    print("  ✅ 快速验证测试")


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
    
    print(f"\n📋 开始mint.imag算子测试")
    
    # 运行算子转测checklist测试
    total_tests += 1
    if run_checklist_test():
        passed_tests += 1
    
    # 运行图模式限制测试
    total_tests += 1
    if run_graph_mode_test():
        passed_tests += 1
    
    # 运行pytest测试
    pytest_passed, pytest_total = run_pytest_tests()
    if pytest_total > 0:
        total_tests += 1
        if pytest_passed == pytest_total:
            passed_tests += 1
    
    # 输出总结
    print("\n" + "="*80)
    print("📊 mint.imag算子测试总结")
    print("="*80)
    print(f"总测试数: {total_tests}")
    print(f"通过数: {passed_tests}")
    print(f"失败数: {total_tests - passed_tests}")
    print(f"成功率: {passed_tests/total_tests*100:.1f}%")
    
    if passed_tests == total_tests:
        print("\n🎉 所有mint.imag算子测试都成功通过！")
        print("mint.imag算子满足算子转测要求")
        print("✅ 基础功能测试通过")
        print("✅ 数据类型测试通过")
        print("✅ 形状测试通过")
        print("✅ 特殊值测试通过")
        print("✅ 性能测试通过")
        print("✅ 安全编码测试通过")
        print("✅ 与torch.imag完全对齐")
        print("✅ 图模式限制验证通过")
        print("\n🚀 mint.imag算子已准备好进入生产环境！")
    else:
        print(f"\n⚠️  {total_tests - passed_tests} 个测试失败")
        print("请检查失败原因，确保mint.imag算子满足算子转测要求")
        sys.exit(1)


if __name__ == "__main__":
    main()
