#!/usr/bin/env python3
import re
import sys
from datetime import datetime


def add_timing_to_flash_attention(filename):
    # 读取文件内容
    with open(filename, 'r') as f:
        content = f.read()

    # 定义要添加计时代码的函数名
    target_function = "Pyboost_FlashAttentionScore_Base"

    # 查找目标函数的开始和结束位置
    function_pattern = r'PYNATIVE_EXPORT PyObject\* ' + re.escape(target_function) + r'\([^)]*\)\s*\{[^}]*\}'
    match = re.search(function_pattern, content, re.DOTALL)

    if not match:
        print(f"Warning: Function {target_function} not found in {filename}")
        # 尝试更宽松的匹配模式
        function_pattern = r'PyObject\* ' + re.escape(target_function) + r'\([^)]*\)\s*\{[^}]*\}'
        match = re.search(function_pattern, content, re.DOTALL)
        if not match:
            print(f"Function {target_function} still not found with alternative pattern")
            return False

    # 提取函数内容
    function_content = match.group(0)
    print(f"Found function {target_function}, length: {len(function_content)}")

    # 检查是否已经添加了计时代码（避免重复添加）
    if "std::chrono::high_resolution_clock::now()" in function_content:
        print(f"Timing code already exists in {target_function}")
        return True

    # 定义要添加计时的转换器方法及其参数
    converter_calls = [
        ("query", "ToTensor", "args, kIndex0"),
        ("key", "ToTensor", "args, kIndex1"),
        ("value", "ToTensor", "args, kIndex2"),
        ("real_shift", "ToTensorOptional", "args, kIndex3"),
        ("drop_mask", "ToTensorOptional", "args, kIndex4"),
        ("padding_mask", "ToTensorOptional", "args, kIndex5"),
        ("attn_mask", "ToTensorOptional", "args, kIndex6"),
        ("prefix", "ToIntListOptional<CPythonTuple>", "args, kIndex7"),
        ("actual_seq_qlen", "ToIntListOptional<CPythonTuple>", "args, kIndex8"),
        ("actual_seq_kvlen", "ToIntListOptional<CPythonTuple>", "args, kIndex9"),
        ("head_num", "ToInt", "args, kIndex10"),
        ("keep_prob", "ToFloat", "args, kIndex11"),
        ("scale_value", "ToFloat", "args, kIndex12"),
        ("pre_tokens", "ToInt", "args, kIndex13"),
        ("next_tokens", "ToInt", "args, kIndex14"),
        ("inner_precise", "ToInt", "args, kIndex15"),
        ("input_layout", "ToInt", "args, kIndex16"),
        ("sparse_mode", "ToInt", "args, kIndex17")
    ]

    # 为每个转换器方法调用添加计时
    modified_function = function_content
    for var_name, method, args in converter_calls:
        # 构建匹配模式
        pattern = r'(\s*)auto\s+' + re.escape(var_name) + r'\s*=\s*converter\.' + re.escape(method) + r'\(' + re.escape(
            args) + r'\);'

        # 查找匹配
        match_line = re.search(pattern, modified_function, re.DOTALL)
        if match_line:
            indent = match_line.group(1)

            # 添加计时代码（紧凑格式，无多余空行）
            timing_code = f"""{indent}auto start_{var_name} = std::chrono::high_resolution_clock::now();
{indent}auto {var_name} = converter.{method}({args});
{indent}auto end_{var_name} = std::chrono::high_resolution_clock::now();
{indent}auto duration_{var_name} = std::chrono::duration_cast<std::chrono::microseconds>(end_{var_name} - start_{var_name});
{indent}std::cout << "[FlashAttentionScore] Converter::{method} for {var_name} took: " << duration_{var_name}.count() << " us" << std::endl;
"""

            # 替换原始行
            modified_function = modified_function.replace(match_line.group(0), timing_code)
            print(f"Added timing for {var_name}")
        else:
            print(f"Warning: Could not find converter call for {var_name}")

    # 检查并添加必要的头文件（如果尚未包含）
    modified_content = content

    # 检查是否已经包含 <chrono>
    if '#include <chrono>' not in modified_content:
        # 在第一个 #include 之后添加 <chrono>
        modified_content = re.sub(
            r'(#include.*\n)',
            r'\1#include <chrono>\n',
            modified_content, count=1
        )
        print("Added #include <chrono>")

    # 检查是否已经包含 <iostream>
    if '#include <iostream>' not in modified_content:
        # 在第一个 #include 之后添加 <iostream>
        modified_content = re.sub(
            r'(#include.*\n)',
            r'\1#include <iostream>\n',
            modified_content, count=1
        )
        print("Added #include <iostream>")

    # 替换原始函数内容为修改后的内容
    modified_content = modified_content.replace(function_content, modified_function)

    # 添加时间戳注释
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    modified_content = f"// Timing code added automatically on {timestamp}\n{modified_content}"

    # 写回文件
    with open(filename, 'w') as f:
        f.write(modified_content)

    print(f"Successfully added timing code to {target_function}")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python add_flash_attention_timing.py <filename>")
        sys.exit(1)

    success = add_timing_to_flash_attention(sys.argv[1])
    if success:
        print("Timing code added successfully")
    else:
        print("Failed to add timing code")
    sys.exit(0 if success else 1)