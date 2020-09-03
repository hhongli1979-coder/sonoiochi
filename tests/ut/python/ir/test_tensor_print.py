# Copyright 2020 Huawei Technologies Co., Ltd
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
import os
import re

py_path = os.path.realpath("./ir/util_tensor_print.py")
print('py_path', py_path)

def check_print(cmd, expect):
    res = os.popen(cmd)
    lines = res.readlines()
    data = ''.join(lines)
    res_search = re.search(r'Tensor shape(.*?)\nval(.*?)\n|Tensor[(]shape(.*?)dtype(.*?)[)]', data, re.DOTALL)
    assert res_search is not None
    result = res_search.group()
    if result.find('.'):
        # Convert decimals to asterisks, such as 0.01 --> *.** and 1.0e+2 --> *.*e**
        result = re.sub(r'\d+\.\d+|e[\+|\-]\d+', num_to_asterisk, result, re.DOTALL)
    assert repr(result) == repr(expect)

def num_to_asterisk(data):
    # Convert number and +/- to asterisk
    return re.sub(r'\d|[\+|\-]', '*', data.group())

def test_print_scalar_bool():
    cmd = "python " + py_path + " scalar bool"
    expect = "Tensor shape:[1] bool\nval:True\n"
    check_print(cmd, expect)

def test_print_scalar_uint8():
    cmd = "python " + py_path + " scalar uint8"
    expect = "Tensor shape:[1] uint8_t\nval:1\n"
    check_print(cmd, expect)

def test_print_scalar_int8():
    cmd = "python " + py_path + " scalar int8"
    expect = "Tensor shape:[1] int8_t\nval:-1\n"
    check_print(cmd, expect)

def test_print_scalar_uint16():
    cmd = "python " + py_path + " scalar uint16"
    expect = "Tensor shape:[1] uint16_t\nval:1\n"
    check_print(cmd, expect)

def test_print_scalar_int16():
    cmd = "python " + py_path + " scalar int16"
    expect = "Tensor shape:[1] int16_t\nval:-1\n"
    check_print(cmd, expect)

def test_print_scalar_uint32():
    cmd = "python " + py_path + " scalar uint32"
    expect = "Tensor shape:[1] uint32_t\nval:1\n"
    check_print(cmd, expect)

def test_print_scalar_int32():
    cmd = "python " + py_path + " scalar int32"
    expect = "Tensor shape:[1] int32_t\nval:-1\n"
    check_print(cmd, expect)

def test_print_scalar_uint64():
    cmd = "python " + py_path + " scalar uint64"
    expect = "Tensor shape:[1] uint64_t\nval:1\n"
    check_print(cmd, expect)

def test_print_scalar_int64():
    cmd = "python " + py_path + " scalar int64"
    expect = "Tensor shape:[1] int64_t\nval:-1\n"
    check_print(cmd, expect)

def test_print_scalar_float16():
    cmd = "python " + py_path + " scalar float16"
    expect = "Tensor shape:[1] float16\nval:*.*******\n"
    check_print(cmd, expect)

def test_print_scalar_float32():
    cmd = "python " + py_path + " scalar float32"
    expect = "Tensor shape:[1] float\nval:*.**\n"
    check_print(cmd, expect)

def test_print_scalar_float64():
    cmd = "python " + py_path + " scalar float64"
    expect = "Tensor shape:[1] double\nval:*.**\n"
    check_print(cmd, expect)

def test_print_array_bool():
    cmd = "python " + py_path + " array bool"
    expect = "Tensor(shape=[2, 2], dtype=Bool,\n[[ True False]\n [False  True]])"
    check_print(cmd, expect)

def test_print_array_uint8():
    cmd = "python " + py_path + " array uint8"
    expect = "Tensor(shape=[2, 3], dtype=UInt8,\n[[  1   2   3]\n [  4   5   6]])"
    check_print(cmd, expect)

def test_print_array_int8():
    cmd = "python " + py_path + " array int8"
    expect = "Tensor(shape=[2, 3], dtype=Int8,\n[[  -1    2   -3]\n [  -4    5   -6]])"
    check_print(cmd, expect)

def test_print_array_uint16():
    cmd = "python " + py_path + " array uint16"
    expect = "Tensor(shape=[2, 3], dtype=UInt16,\n[[    1     2     3]\n [    4     5     6]])"
    check_print(cmd, expect)

def test_print_array_int16():
    cmd = "python " + py_path + " array int16"
    expect = "Tensor(shape=[2, 3], dtype=Int16,\n[[    -1      2     -3]\n [    -4      5     -6]])"
    check_print(cmd, expect)

def test_print_array_uint32():
    cmd = "python " + py_path + " array uint32"
    expect = "Tensor(shape=[2, 3], dtype=UInt32,\n[[         1          2          3]\n " \
             "[         4          5          6]])"
    check_print(cmd, expect)

def test_print_array_int32():
    cmd = "python " + py_path + " array int32"
    expect = "Tensor(shape=[2, 3], dtype=Int32,\n[[         -1           2          -3]\n " \
             "[         -4           5          -6]])"
    check_print(cmd, expect)

def test_print_array_uint64():
    cmd = "python " + py_path + " array uint64"
    expect = "Tensor(shape=[2, 3], dtype=UInt64,\n[[1 2 3]\n [4 5 6]])"
    check_print(cmd, expect)

def test_print_array_int64():
    cmd = "python " + py_path + " array int64"
    expect = "Tensor(shape=[2, 3], dtype=Int64,\n[[-1  2 -3]\n [-4  5 -6]])"
    check_print(cmd, expect)

def test_print_array_float16():
    cmd = "python " + py_path + " array float16"
    expect = "Tensor(shape=[2, 3], dtype=Float16,\n[[ *.****e***  *.****e***  *.****e***]\n " \
             "[ *.****e***  *.****e***  *.****e***]])"
    check_print(cmd, expect)

def test_print_array_float32():
    cmd = "python " + py_path + " array float32"
    expect = "Tensor(shape=[2, 3], dtype=Float32,\n[[ *.********e***  *.********e***  *.********e***]\n " \
             "[ *.********e***  *.********e***  *.********e***]])"
    check_print(cmd, expect)

def test_print_array_float64():
    cmd = "python " + py_path + " array float64"
    expect = "Tensor(shape=[2, 3], dtype=Float64,\n[[ *.********e***  *.********e***  *.********e***]\n " \
             "[ *.********e***  *.********e***  *.********e***]])"
    check_print(cmd, expect)
