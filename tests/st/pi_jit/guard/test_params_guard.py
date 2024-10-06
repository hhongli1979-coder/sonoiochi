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
"""Test guard for params"""

import mindspore as ms
from mindspore import Tensor, context, jit, ops
from mindspore._c_expression import get_code_extra

from tests.mark_utils import arg_mark
from ..share.utils import match_array, assert_executed_by_graph_mode

jit_cfg = {"compile_with_try": False, 'print_after_all': True, 'print_guard': True, 'LOG_GUARD_PERF': True,
           'LOG_PERF': True}
context.set_context(mode=context.PYNATIVE_MODE)


def assert_no_graph_break(func, call_count: int = None):
    jcr = get_code_extra(getattr(func, "__wrapped__", func))
    assert jcr is not None
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0
    if call_count is not None:
        assert jcr['code']['call_count_'] == call_count


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_guard_for_int_param():
    """
    Feature: Test guard for int param.
    Description: Modify the value of int param.
    Expectation: Should recompile.
    """

    @jit(mode='PIJit', jit_config=jit_cfg)
    def fn(x: Tensor, i: int):
        return ops.add(x, i)

    x = Tensor([1, 2, 3, 4], dtype=ms.float32)

    for i in range(1, 5):
        o = fn(x, i)
        match_array(x + i, o)
        assert_executed_by_graph_mode(fn, call_count=1)

    for i in range(1, 5):
        o = fn(x, i)
        match_array(x + i, o)
        assert_executed_by_graph_mode(fn, call_count=2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_guard_for_list_length():
    """
    Feature: Test guard for list param.
    Description: Modify the list length.
    Expectation: Should recompile.
    """

    @jit(mode='PIJit', jit_config=jit_cfg)
    def fn(x: Tensor, lst: list):
        return ops.add(x, lst[0])

    x = Tensor([1, 2, 3, 4], dtype=ms.float32)

    for i in range(1, 5):
        o = fn(x, [1] * i)
        match_array(x + 1, o)
        assert_executed_by_graph_mode(fn, call_count=1)

    for i in range(1, 5):
        o = fn(x, [1] * i)
        match_array(x + 1, o)
        assert_executed_by_graph_mode(fn, call_count=2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_guard_for_list_element_type():
    """
    Feature: Test guard for list param.
    Description: Modify the list length.
    Expectation: Should recompile.
    """

    @jit(mode='PIJit', jit_config=jit_cfg)
    def fn(x: Tensor, lst: list):
        return ops.add(x, lst[0])

    x = Tensor([1, 2, 3, 4], dtype=ms.float32)

    for i in range(3):
        lst = [1, 2, 3]
        lst[i] = float(lst[i])
        o = fn(x, lst)
        match_array(x + 1, o)
        assert_executed_by_graph_mode(fn, call_count=1)

    for i in range(3):
        lst = [1, 2, 3]
        lst[i] = float(lst[i])
        o = fn(x, lst)
        match_array(x + 1, o)
        assert_executed_by_graph_mode(fn, call_count=2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_guard_for_list_element_value():
    """
    Feature: Test guard for list.
    Description: Modify the value of int param.
    Expectation: Should recompile.
    """

    @jit(mode='PIJit', jit_config=jit_cfg)
    def fn(x: Tensor, lst: list):
        return ops.add(x, lst[0])

    x = Tensor([1, 2, 3, 4], dtype=ms.float32)

    for i in range(1, 5):
        o = fn(x, [i, i, i])
        match_array(x + i, o)
        assert_executed_by_graph_mode(fn, call_count=1)

    for i in range(1, 5):
        o = fn(x, [i, i, i])
        match_array(x + i, o)
        assert_executed_by_graph_mode(fn, call_count=2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_guard_list_vs_tuple():
    """
    Feature: Test guard for list vs tuple.
    Description: Modify the param from list to tuple.
    Expectation: Should recompile.
    """

    @jit(mode='PIJit', jit_config=jit_cfg)
    def fn(x: Tensor, container):
        return ops.add(x, container[0])

    x = Tensor([1, 2, 3, 4], dtype=ms.float32)

    o = fn(x, [1, 2, 3])
    match_array(x + 1, o)
    assert_executed_by_graph_mode(fn, call_count=1)

    o = fn(x, (1, 2, 3))
    match_array(x + 1, o)
    assert_executed_by_graph_mode(fn, call_count=1)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_guard_for_dict_length():
    """
    Feature: Test guard for dict param.
    Description: Modify the dict length.
    Expectation: Should recompile.
    """

    @jit(mode='PIJit', jit_config=jit_cfg)
    def fn(x: Tensor, d: dict):
        return ops.add(x, d['1'])

    x = Tensor([1, 2, 3, 4], dtype=ms.float32)

    d = {'1': 1, '2': 2, '3': 3}
    o = fn(x, d)
    match_array(x + 1, o)
    assert_executed_by_graph_mode(fn, call_count=1)

    d['4'] = 4
    o = fn(x, d)
    match_array(x + 1, o)
    assert_executed_by_graph_mode(fn, call_count=1)

    d.pop('4')
    d.pop('2')
    o = fn(x, d)
    match_array(x + 1, o)
    assert_executed_by_graph_mode(fn, call_count=1)
