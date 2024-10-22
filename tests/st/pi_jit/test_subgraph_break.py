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
"""test graph break in call_function"""
import sys
import pytest

from mindspore import Tensor, jit, context, ops
from mindspore._c_expression import get_code_extra

from .share.utils import match_array
from tests.mark_utils import arg_mark

context.set_context(mode=context.PYNATIVE_MODE)


def fib():
    p, q = 0, 1
    while True:
        yield p
        p, q = q, p + q


# this generator is only used to trigger graph-break
G = fib()

jit_cfg = {'compile_with_try': False}


def assert_graph_break_count(func, break_count: int):
    jcr = get_code_extra(func)
    assert jcr is not None
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == break_count


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_call_function_graph_break_two_layers_v1():
    """
    Feature: test graph break in call_function.
    Description: one graph break in f2.
    Expectation: The result of PIJit is same as pynative.
    """
    context.set_context(mode=context.PYNATIVE_MODE)

    def f2(x: Tensor):
        a = x + 1  # alive local
        next(G)  # break
        return a * 2

    def f1(x: Tensor):
        y = f2(x)
        return y + 1

    x = Tensor([1, 2, 3])
    o1 = f1(x)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    x = Tensor([1, 2, 3])
    o2 = f1(x)

    match_array(o1, o2)
    assert_graph_break_count(f1, 1)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_call_function_graph_break_two_layers_v2():
    """
    Feature: test graph break in call_function.
    Description: one graph break in f2.
    Expectation: The result of PIJit is same as pynative.
    """
    context.set_context(mode=context.PYNATIVE_MODE)

    def f2(x: Tensor):
        a = x + 1  # alive local
        next(G)  # break
        return a * 2

    def f1(x: Tensor):
        y = x * 2  # alive local
        z = f2(x)
        return y + z

    x = Tensor([1, 2, 3])
    o1 = f1(x)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    x = Tensor([1, 2, 3])
    o2 = f1(x)

    match_array(o1, o2)
    assert_graph_break_count(f1, 1)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_call_function_graph_break_two_layers_v3():
    """
    Feature: test graph break in call_function.
    Description: one graph break in f2.
    Expectation: The result of PIJit is same as pynative.
    """
    context.set_context(mode=context.PYNATIVE_MODE)

    def f2(x: Tensor):
        a = x + 1  # alive local
        d = {'k': 2}  # alive local, unsupported output
        next(G)  # break
        return a * d['k']

    def f1(x: Tensor):
        y = x * 2  # alive local
        z = f2(x)
        return y + z

    x = Tensor([1, 2, 3])
    o1 = f1(x)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    x = Tensor([1, 2, 3])
    o2 = f1(x)

    match_array(o1, o2)
    assert_graph_break_count(f1, 1)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_call_function_graph_break_two_layers_v4():
    """
    Feature: test graph break in call_function.
    Description: one graph break in f2.
    Expectation: The result of PIJit is same as pynative.
    """
    context.set_context(mode=context.PYNATIVE_MODE)

    def f2(x: Tensor):
        a = x + 1  # alive local
        d = {'k': 2}  # alive local, unsupported output
        next(G)  # break
        return a * d['k']

    def f1(x: Tensor):
        y = x * 2  # alive local
        d = {'bias': 1}  # alive local, unsupported output
        z = f2(x)
        return y + z + d['bias']

    x = Tensor([1, 2, 3])
    o1 = f1(x)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    x = Tensor([1, 2, 3])
    o2 = f1(x)

    match_array(o1, o2)
    assert_graph_break_count(f1, 1)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_call_function_graph_break_three_layers_v1():
    """
    Feature: test graph break in call_function.
    Description: one graph break in f3.
    Expectation: The result of PIJit is same as pynative.
    """
    context.set_context(mode=context.PYNATIVE_MODE)

    def f3(x: Tensor):
        a = x + 1  # alive local
        b = x * 2  # alive local
        next(G)  # break
        return a + b

    def f2(x: Tensor):
        a = x + 1  # alive local
        b = x * 2  # alive local
        c = f3(x)  # break
        return a + b + c

    def f1(x: Tensor):
        a = x + 1  # alive local
        b = x * 2  # alive local
        c = f2(x)
        return a + b + c

    x = Tensor([1, 2, 3])
    o1 = f1(x)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    x = Tensor([1, 2, 3])
    o2 = f1(x)

    match_array(o1, o2)
    assert_graph_break_count(f1, 1)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_call_function_graph_break_three_layers_v2():
    """
    Feature: test graph break in call_function.
    Description: two graph breaks in f3.
    Expectation: The result of PIJit is same as pynative.
    """
    context.set_context(mode=context.PYNATIVE_MODE)

    def f3(x: Tensor):
        a = x + 1  # alive local
        next(G)  # break
        b = x * 2  # alive local
        next(G)  # break
        return a + b

    def f2(x: Tensor):
        a = x + 1  # alive local
        c = f3(x)  # break
        b = x * 2  # alive local
        next(G)  # break
        return a + b + c

    def f1(x: Tensor):
        a = x + 1  # alive local
        b = x * 2  # alive local
        c = f2(x)
        return a + b + c

    x = Tensor([1, 2, 3])
    o1 = f1(x)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    x = Tensor([1, 2, 3])
    o2 = f1(x)

    match_array(o1, o2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_call_function_graph_break_in_loop():
    """
    Feature: test graph break in call_function.
    Description: graph break in for loop.
    Expectation: The result of PIJit is same as pynative.
    """
    context.set_context(mode=context.PYNATIVE_MODE)

    def f2(x: Tensor):
        for i in range(5):
            if i % 2 == 0:
                x += 1
            else:
                next(G)  # break
        return x

    def f1(x: Tensor):
        a = f2(x)
        return a + x

    x = Tensor([1, 2, 3])
    o1 = f1(x)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    x = Tensor([1, 2, 3])
    o2 = f1(x)

    match_array(o1, o2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_call_function_graph_break_in_recursion():
    """
    Feature: test graph break in call_function.
    Description: graph break in recursion.
    Expectation: The result of PIJit is same as pynative.
    """
    context.set_context(mode=context.PYNATIVE_MODE)

    def f2(x: Tensor, n: int):
        if n == 0:
            return x
        x += 1
        next(G)
        return f2(x, n - 1)

    def f1(x: Tensor):
        n = 3  # assert n >= 0
        a = f2(x, n)
        return a + x

    x = Tensor([1, 2, 3])
    o1 = f1(x)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    x = Tensor([1, 2, 3])
    o2 = f1(x)

    match_array(o1, o2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_break_at_first_statement():
    """
    Feature: test graph break in call_function.
    Description: graph break at first statement.
    Expectation: The result of PIJit is same as pynative.
    """

    def f3():
        next(G)  # break
        a = Tensor([2, 4, 6])
        return a + 1

    def f2():
        a = f3()
        return ops.mul(a, 2)

    def f1(x: Tensor, y: Tensor):
        z = f2()
        return x + y + z

    x = Tensor([1, 2, 3])
    y = Tensor([1, 1, 1])
    o1 = f1(x, y)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    o2 = f1(x, y)

    match_array(o1, o2)
    assert_graph_break_count(f1, 1)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_break_at_first_statement():
    """
    Feature: test graph break in call_function.
    Description: graph break at first statement.
    Expectation: The result of PIJit is same as pynative.
    """

    def f3():
        next(G)  # break
        a = Tensor([2, 4, 6])
        return a + 1

    def f2():
        a = f3()
        return ops.mul(a, 2)

    def f1(x: Tensor, y: Tensor):
        z = f2()
        return x - y - z

    x = Tensor([1, 2, 3])
    y = Tensor([1, 1, 1])
    o1 = f1(x, y)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    o2 = f1(x, y)

    match_array(o1, o2)
    assert_graph_break_count(f1, 1)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_param_is_dict_and_is_alive_local():
    """
    Feature: test graph break in call_function.
    Description: param is dict, and it is alive local.
    Expectation: The result of PIJit is same as pynative.
    """

    def f2(x: Tensor, d: dict):
        a = ops.add(d['a'], x)
        next(G)  # break
        b = ops.sub(d['b'], x)
        return a, b

    def f1(x: Tensor, y: Tensor):
        d = {'a': x + y, 'b': x - y}
        a, b = f2(x, d)
        return a * b

    x = Tensor([1, 2, 3])
    y = Tensor([1, 1, 1])
    o1 = f1(x, y)

    f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    o2 = f1(x, y)

    match_array(o1, o2)
    assert_graph_break_count(f1, 1)
