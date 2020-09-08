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
from subprocess import Popen, PIPE
import pytest

cur_path = os.path.split(os.path.realpath(__file__))[0]
py_path = f"{cur_path}/tensor_print_utils.py"

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def check_print(params, expect):
    p = Popen(["python", py_path], shell=False, stdout=PIPE, stderr=PIPE)
    out, _ = p.communicate(params)
    res = re.search(r'Tensor shape(.*?)\nval(.*?)\n|Tensor[(]shape(.*?)dtype(.*?)[)]', out.decode('utf-8'), re.DOTALL)
    if res.find('.'):
        # Convert decimals to asterisks, such as 0.01 --> *.** and 1.0e+2 --> *.*e**
        res = re.sub(r'\d+\.\d+|e[\+|\-]\d+', num_to_asterisk, res, re.DOTALL)
    assert repr(res) == repr(expect)

def num_to_asterisk(data):
    # Convert number and +/- to asterisk
    return re.sub(r'\d|[\+|\-]', '*', data.group())

def test_print_scalar_bool():
    params = "bool"
    expect = "Tensor shape:[1] bool\nval:True\n "
    check_print(params, expect)

def test_print_scalar_uint8():
    params = "uint8"
    expect = "Tensor shape:[1] uint8_t\nval:1\n "
    check_print(params, expect)

def test_print_scalar_int8():
    params = "int8"
    expect = "Tensor shape:[1] int8_t\nval:-1\n "
    check_print(params, expect)

def test_print_scalar_uint16():
    params = "uint16"
    expect = "Tensor shape:[1] uint16_t\nval:1\n "
    check_print(params, expect)

def test_print_scalar_int16():
    params = "int16"
    expect = "Tensor shape:[1] int16_t\nval:-1\n "
    check_print(params, expect)

def test_print_scalar_uint32():
    params = "uint32"
    expect = "Tensor shape:[1] uint32_t\nval:1\n "
    check_print(params, expect)

def test_print_scalar_int32():
    params = "int32"
    expect = "Tensor shape:[1] int32_t\nval:-1\n "
    check_print(params, expect)

def test_print_scalar_uint64():
    params = "uint64"
    expect = "Tensor shape:[1] uint64_t\nval:1\n "
    check_print(params, expect)

def test_print_scalar_int64():
    params = "int64"
    expect = "Tensor shape:[1] int64_t\nval:-1\n "
    check_print(params, expect)

def test_print_scalar_float16():
    params = "float16"
    expect = "Tensor shape:[1] float16\nval:*.*******\n "
    check_print(params, expect)

def test_print_scalar_float32():
    params = "float32"
    expect = "Tensor shape:[1] float\nval:*.**\n "
    check_print(params, expect)

def test_print_scalar_float64():
    params = "float64"
    expect = "Tensor shape:[1] double\nval:*.**\n "
    check_print(params, expect)

def test_print_array_bool():
    params = "bool"
    expect = "Tensor(shape=[2, 2], dtype=Bool,\n[[ True False]\n [False  True]]) "
    check_print(params, expect)

def test_print_array_uint8():
    params = "uint8"
    expect = "Tensor(shape=[2, 3], dtype=UInt8,\n[[  1   2   3]\n [  4   5   6]]) "
    check_print(params, expect)

def test_print_array_int8():
    params = "int8"
    expect = "Tensor(shape=[2, 3], dtype=Int8,\n[[  -1    2   -3]\n [  -4    5   -6]]) "
    check_print(params, expect)

def test_print_array_uint16():
    params = "uint16"
    expect = "Tensor(shape=[2, 3], dtype=UInt16,\n[[    1     2     3]\n [    4     5     6]]) "
    check_print(params, expect)

def test_print_array_int16():
    params = "int16"
    expect = "Tensor(shape=[2, 3], dtype=Int16,\n[[    -1      2     -3]\n [    -4      5     -6]]) "
    check_print(params, expect)

def test_print_array_uint32():
    params = "uint32"
    expect = "Tensor(shape=[2, 3], dtype=UInt32,\n[[         1          2          3]\n " \
             "[         4          5          6]]) "
    check_print(params, expect)

def test_print_array_int32():
    params = "int32"
    expect = "Tensor(shape=[2, 3], dtype=Int32,\n[[         -1           2          -3]\n " \
             "[         -4           5          -6]]) "
    check_print(params, expect)

def test_print_array_uint64():
    params = "uint64"
    expect = "Tensor(shape=[2, 3], dtype=UInt64,\n[[1 2 3]\n [4 5 6]]) "
    check_print(params, expect)

def test_print_array_int64():
    params = "int64"
    expect = "Tensor(shape=[2, 3], dtype=Int64,\n[[-1  2 -3]\n [-4  5 -6]]) "
    check_print(params, expect)

def test_print_array_float16():
    params = "float16"
    expect = "Tensor(shape=[2, 3], dtype=Float16,\n[[ *.****e***  *.****e***  *.****e***]\n " \
             "[ *.****e***  *.****e***  *.****e***]]) "
    check_print(params, expect)

def test_print_array_float32():
    params = "float32"
    expect = "Tensor(shape=[2, 3], dtype=Float32,\n[[ *.********e***  *.********e***  *.********e***]\n " \
             "[ *.********e***  *.********e***  *.********e***]]) "
    check_print(params, expect)

def test_print_array_float64():
    params = "float64"
    expect = "Tensor(shape=[2, 3], dtype=Float64,\n[[ *.********e***  *.********e***  *.********e***]\n " \
             "[ *.********e***  *.********e***  *.********e***]]) "
    check_print(params, expect)
