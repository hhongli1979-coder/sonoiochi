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
"""Test dict method"""
import pytest 
from mindspore import jit, context
from tests.mark_utils import arg_mark
from mindspore._c_expression import get_code_extra

def check_dict_and_func_compile_state(func, dict1, dict2):
    func(dict1)
    func = jit(func, mode='PIJit')
    func(dict2)
    assert dict1 == dict2
    jcr = get_code_extra(func.__wrapped__)
    assert jcr is not None
    assert jcr['break_count_'] == 0
    assert jcr['compile_count_'] == 1
    assert jcr['stat'] == 'GRAPH_CALLABLE'

def check_dict_return_and_func_compile_state(func, dict1, dict2):
    ret_dict1 = func(dict1)
    func = jit(func, mode='PIJit')
    ret_dict2 = func(dict2)
    assert ret_dict1 == ret_dict2
    jcr = get_code_extra(func.__wrapped__)
    assert jcr is not None
    assert jcr['break_count_'] == 0
    assert jcr['compile_count_'] == 1
    assert jcr['stat'] == 'GRAPH_CALLABLE'

def dict_pop(d):
    d.pop('a')

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [dict_pop])
@pytest.mark.parametrize('dict1', [{'a': 90, 'b': 85}])
@pytest.mark.parametrize('dict2', [{'a': 90, 'b': 85}])
def test_dict_pop(func, dict1, dict2):
    """
    Feature: ALL TO ALL
    Description: test cases for dict_pop in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_dict_and_func_compile_state(func, dict1, dict2)

def dict_get(d):
    return d.get('b')

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [dict_get])
@pytest.mark.parametrize('dict1', [{'a': 90, 'b': 85}])
@pytest.mark.parametrize('dict2', [{'a': 90, 'b': 85}])
def test_dict_get(func, dict1, dict2):
    """
    Feature: ALL TO ALL
    Description: test cases for dict_get in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_dict_return_and_func_compile_state(func, dict1, dict2)

def dict_insert(d):
    d['a'] = 90

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [dict_insert])
@pytest.mark.parametrize('dict1', [{}])
@pytest.mark.parametrize('dict2', [{}])
def test_dict_insert(func, dict1, dict2):
    """
    Feature: ALL TO ALL
    Description: test cases for dict_insert in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_dict_and_func_compile_state(func, dict1, dict2)

def dict_pop_ret(d):
    d.pop('a')
    return d

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [dict_pop_ret])
@pytest.mark.parametrize('dict1', [{'a': 90, 'b': 85}])
@pytest.mark.parametrize('dict2', [{'a': 90, 'b': 85}])
def test_dict_pop_ret(func, dict1, dict2):
    """
    Feature: ALL TO ALL
    Description: test cases for dict_pop_ret in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_dict_return_and_func_compile_state(func, dict1, dict2)

def dict_insert_ret(d):
    d['a'] = 90
    return d

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [dict_insert_ret])
@pytest.mark.parametrize('dict1', [{}])
@pytest.mark.parametrize('dict2', [{}])
def test_dict_insert_ret(func, dict1, dict2):
    """
    Feature: ALL TO ALL
    Description: test cases for dict_insert_ret in PYNATIVE mode
    Expectation: the redsult match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_dict_return_and_func_compile_state(func, dict1, dict2)