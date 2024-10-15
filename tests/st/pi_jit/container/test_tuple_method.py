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
"""Test tuple method"""
import pytest 
from mindspore import jit, context
from tests.mark_utils import arg_mark
from mindspore._c_expression import get_code_extra

def check_tuple_and_func_compile_state(func, tuple1, tuple2):
    func(tuple1)
    func = jit(func, mode='PIJit')
    func(tuple2)
    assert tuple1 == tuple2
    jcr = get_code_extra(func.__wrapped__)
    assert jcr is not None
    assert jcr['break_count_'] == 0
    assert jcr['compile_count_'] == 1
    assert jcr['stat'] == 'GRAPH_CALLABLE'

def tuple_test(t):
    t[2][0] = 'X'
    t[2][1] = 'Y'

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('func', [tuple_test])
@pytest.mark.parametrize('tuple1', [('a', 'b', ['A', 'B'])])
@pytest.mark.parametrize('tuple2', [('a', 'b', ['A', 'B'])])
def test_tuple(func, tuple1, tuple2):
    """
    Feature: ALL TO ALL
    Description: test cases for tuple in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    check_tuple_and_func_compile_state(func, tuple1, tuple2)