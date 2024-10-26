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
"""Test set method"""
import pytest 
from mindspore import jit, context
from tests.mark_utils import arg_mark
from mindspore._c_expression import get_code_extra

def check_set_and_func_compile_state(func, set1, set2):
    func(set1)
    func = jit(func, mode='PIJit')
    func(set2)
    assert set1 == set2
    jcr = get_code_extra(func.__wrapped__)
    assert jcr is not None
    assert jcr['break_count_'] == 1
    assert jcr['compile_count_'] == 1
    assert jcr['stat'] == 'GRAPH_CALLABLE'

def check_set_return_and_func_compile_state(func, set1, set2):
    ret_set1 = func(set1)
    func = jit(func, mode='PIJit')
    ret_set2 = func(set2)
    assert ret_set1 == ret_set2
    jcr = get_code_extra(func.__wrapped__)
    assert jcr is not None
    assert jcr['break_count_'] == 1
    assert jcr['compile_count_'] == 1
    assert jcr['stat'] == 'GRAPH_CALLABLE'

def set_add(s):
    s.add(5)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [set_add])
@pytest.mark.parametrize('set1', [{1, 2, 3}])
@pytest.mark.parametrize('set2', [{1, 2, 3}])
def test_set_add(func, set1, set2):
    """
    Feature: ALL TO ALL
    Description: test cases for set_add in PYNATIVE mode
    Expectation: unsupported set add
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_set_and_func_compile_state(func, set1, set2)

def set_remove(s):
    s.remove(2)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [set_remove])
@pytest.mark.parametrize('set1', [{1, 2, 3}])
@pytest.mark.parametrize('set2', [{1, 2, 3}])
def test_set_remove(func, set1, set2):
    """
    Feature: ALL TO ALL
    Description: test cases for set_remove in PYNATIVE mode
    Expectation: unsupported set remove
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_set_and_func_compile_state(func, set1, set2)

def set_add_ret(s):
    s.add(5)
    return s

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [set_add_ret])
@pytest.mark.parametrize('set1', [{1, 2, 3}])
@pytest.mark.parametrize('set2', [{1, 2, 3}])
def test_set_add_ret(func, set1, set2):
    """
    Feature: ALL TO ALL
    Description: test cases for set_add_ret in PYNATIVE mode
    Expectation: unsupported set add return
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_set_return_and_func_compile_state(func, set1, set2)

def set_remove_ret(s):
    s.remove(2)
    return s

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [set_remove_ret])
@pytest.mark.parametrize('set1', [{1, 2, 3}])
@pytest.mark.parametrize('set2', [{1, 2, 3}])
def test_set_remove_ret(func, set1, set2):
    """
    Feature: ALL TO ALL
    Description: test cases for set_remove_ret in PYNATIVE mode
    Expectation: unsupported set remove return
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_set_return_and_func_compile_state(func, set1, set2)