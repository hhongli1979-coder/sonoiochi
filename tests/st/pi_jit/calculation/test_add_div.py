# Copyright 2023 Huawei Technologies Co., Ltd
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
"""Test add_div operation"""
import sys  
import pytest 
from mindspore import numpy as np
from mindspore import ops, Tensor, jit, context
from ..share.utils import match_array
from tests.mark_utils import arg_mark
from mindspore._c_expression import get_code_extra

@pytest.fixture(autouse=True)  
def skip_if_python_version_too_high():  
    if sys.version_info >= (3, 11):  
        pytest.skip("Skipping tests on Python 3.11 and higher.") 

def add_div(a, b, c):
    return a + b / c


@jit(mode="PIJit")
def jit_add_div(a, b, c):
    return a + b / c


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [add_div])
@pytest.mark.parametrize('ms_func', [jit_add_div])
@pytest.mark.parametrize('a', [1, 2.0])
@pytest.mark.parametrize('b', [3, 4.0])
@pytest.mark.parametrize('c', [5, 6.0])
def test_add_div_int_float(func, ms_func, a, b, c):
    """
    Feature: ALL TO ALL
    Description: test cases for add_div in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b, c)
    ms_res = ms_func(a, b, c)
    match_array(ms_res, res, error=1e-5, err_msg=str(ms_res))
    jcr = get_code_extra(ms_func.__wrapped__)
    assert(jcr['break_count_'] == 0)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [add_div])
@pytest.mark.parametrize('ms_func', [jit_add_div])
@pytest.mark.parametrize('a', [1.0, Tensor(ops.fill(np.float32, (2, 3), 8))])
@pytest.mark.parametrize('b', [2.0, Tensor(ops.fill(np.float32, (2, 3), 8))])
@pytest.mark.parametrize('c', [3.0, Tensor(ops.fill(np.float32, (2, 3), 8))])
def test_add_div_float_tensor(func, ms_func, a, b, c):
    """
    Feature: ALL TO ALL
    Description: test cases for add_div in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b, c)
    ms_res = ms_func(a, b, c)
    match_array(ms_res, res, error=1e-5, err_msg=str(ms_res))
    jcr = get_code_extra(ms_func.__wrapped__)
    assert(jcr['break_count_'] == 0)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [add_div])
@pytest.mark.parametrize('ms_func', [jit_add_div])
@pytest.mark.parametrize('a', [(1.0, 2.0, 3.0), Tensor(np.ones((2, 3)).astype(np.float32))])
@pytest.mark.parametrize('b', [(4.0, 5.0, 6.0), Tensor(np.ones((2, 3)).astype(np.float32))])
@pytest.mark.parametrize('c', [(7.0, 8.0, 9.0), Tensor(np.ones((2, 3)).astype(np.float32))])
def test_add_div_tuple_tensor(func, ms_func, a, b, c):
    """
    Feature: ALL TO ALL
    Description: test cases for add_div in PYNATIVE mode
    Expectation: the result match
    """
    if isinstance(b, tuple) and isinstance(c, tuple):
        pytest.skip("b and c cannot both be of type tuple.")
    res = func(a, b, c)
    ms_res = ms_func(a, b, c)
    match_array(ms_res, res, error=1e-5, err_msg=str(ms_res))
    jcr = get_code_extra(ms_func.__wrapped__)
    assert(jcr['break_count_'] == 0)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [add_div])
@pytest.mark.parametrize('ms_func', [jit_add_div])
@pytest.mark.parametrize('a', [[1.0, 2.0, 3.0], Tensor(np.ones((2, 3)).astype(np.float32))])
@pytest.mark.parametrize('b', [[4.0, 5.0, 6.0], Tensor(np.ones((2, 3)).astype(np.float32))])
@pytest.mark.parametrize('c', [[7.0, 8.0, 9.0], Tensor(np.ones((2, 3)).astype(np.float32))])
def test_add_div_list_tensor(func, ms_func, a, b, c):
    """
    Feature: ALL TO ALL
    Description: test cases for add_div in PYNATIVE mode
    Expectation: the result match
    """
    if isinstance(b, list) and isinstance(c, list):
        pytest.skip("b and c cannot both be of type list.")
    res = func(a, b, c)
    ms_res = ms_func(a, b, c)
    match_array(ms_res, res, error=1e-5, err_msg=str(ms_res))
    jcr = get_code_extra(ms_func.__wrapped__)
    assert(jcr['break_count_'] == 0)