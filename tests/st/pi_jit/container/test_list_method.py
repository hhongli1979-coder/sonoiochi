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
"""Test list method"""
import pytest 
from mindspore import jit, context
from tests.mark_utils import arg_mark
from mindspore._c_expression import get_code_extra

def check_list_and_func_compile_state(func, list1, list2):
    func(list1)
    func = jit(func, mode='PIJit')
    func(list2)
    assert list1 == list2
    jcr = get_code_extra(func.__wrapped__)
    assert jcr is not None
    assert jcr['break_count_'] == 0
    assert jcr['compile_count_'] == 1
    assert jcr['stat'] == 'GRAPH_CALLABLE'

def check_list_return_and_func_compile_state(func, list1, list2):
    ret_list1 = func(list1)
    func = jit(func, mode='PIJit')
    ret_list2 = func(list2)
    assert ret_list1 == ret_list2
    jcr = get_code_extra(func.__wrapped__)
    assert jcr is not None
    assert jcr['break_count_'] == 0
    assert jcr['compile_count_'] == 1
    assert jcr['stat'] == 'GRAPH_CALLABLE'

def list_append(a):
    a.append(3)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [list_append])
@pytest.mark.parametrize('list1', [[1, 2]])
@pytest.mark.parametrize('list2', [[1, 2]])
def test_list_append(func, list1, list2):
    """
    Feature: ALL TO ALL
    Description: test cases for list_append in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_list_and_func_compile_state(func, list1, list2)

def list_append_list(a):
    b = [3]
    a.append(b)
    b[0] = 1

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [list_append_list])
@pytest.mark.parametrize('list1', [[1, 2]])
@pytest.mark.parametrize('list2', [[1, 2]])
def test_list_append_list(func, list1, list2):
    """
    Feature: ALL TO ALL
    Description: test cases for list_append_list in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_list_and_func_compile_state(func, list1, list2)

def list_insert(a):
    b = 2
    a.insert(1, b)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [list_insert])
@pytest.mark.parametrize('list1', [[1, 3, 4]])
@pytest.mark.parametrize('list2', [[1, 3, 4]])
def test_list_insert(func, list1, list2):
    """
    Feature: ALL TO ALL
    Description: test cases for list_insert in PYNATIVE mode
    Expectation: unsupported list insert
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    func(list1)
    func = jit(func, mode='PIJit')
    func(list2)
    assert list1 == list2
    jcr = get_code_extra(func.__wrapped__)
    assert jcr is not None
    assert jcr['break_count_'] == 1
    assert jcr['compile_count_'] == 1
    assert jcr['stat'] == 'GRAPH_CALLABLE'

def list_pop_1(a):
    a.pop()

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [list_pop_1])
@pytest.mark.parametrize('list1', [[1, 3, 4]])
@pytest.mark.parametrize('list2', [[1, 3, 4]])
def test_list_pop_1(func, list1, list2):
    """
    Feature: ALL TO ALL
    Description: test cases for list_pop_1 in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_list_and_func_compile_state(func, list1, list2)

def list_pop_2(a):
    a.pop(1)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [list_pop_2])
@pytest.mark.parametrize('list1', [[1, 3, 4]])
@pytest.mark.parametrize('list2', [[1, 3, 4]])
def test_list_pop_2(func, list1, list2):
    """
    Feature: ALL TO ALL
    Description: test cases for list_pop_2 in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_list_and_func_compile_state(func, list1, list2)

def list_append_ret(a):
    a.append(1)
    return a

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [list_append_ret])
@pytest.mark.parametrize('list1', [[1, 3, 4]])
@pytest.mark.parametrize('list2', [[1, 3, 4]])
def test_list_append_ret(func, list1, list2):
    """
    Feature: ALL TO ALL
    Description: test cases for list_append_ret in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_list_return_and_func_compile_state(func, list1, list2)

def list_append_list_ret(a):
    b = [1]
    a.append(b)
    b[0] = 5
    return a

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [list_append_list_ret])
@pytest.mark.parametrize('list1', [[1, 3, 4]])
@pytest.mark.parametrize('list2', [[1, 3, 4]])
def test_list_append_list_ret(func, list1, list2):
    """
    Feature: ALL TO ALL
    Description: test cases for list_append_list_ret in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_list_return_and_func_compile_state(func, list1, list2)

def list_pop_1_ret(a):
    a.pop()
    return a

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [list_pop_1_ret])
@pytest.mark.parametrize('list1', [[1, 3, 4]])
@pytest.mark.parametrize('list2', [[1, 3, 4]])
def test_list_pop_1_ret(func, list1, list2):
    """
    Feature: ALL TO ALL
    Description: test cases for list_pop_1_ret in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_list_return_and_func_compile_state(func, list1, list2)

def list_pop_2_ret(a):
    a.pop(1)
    return a

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [list_pop_2_ret])
@pytest.mark.parametrize('list1', [[1, 3, 4]])
@pytest.mark.parametrize('list2', [[1, 3, 4]])
def test_list_pop_2_ret(func, list1, list2):
    """
    Feature: ALL TO ALL
    Description: test cases for list_pop_2_ret in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_list_return_and_func_compile_state(func, list1, list2)