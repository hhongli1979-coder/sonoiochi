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
import random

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


GLOBAL_SCALE = 2.0
GLOBAL_TENSOR = ops.ones((4, 4))


def f2(input_tensor: Tensor,
       weights: Tensor,
       params: dict,
       sizes: tuple,
       count: int,
       tensors_list: list) -> tuple:
    outer_tensor = input_tensor * weights

    def f3(tensor1: Tensor,
           tensor2: Tensor,
           scale: float,
           config: dict,
           dims: tuple,
           values: list,
           flag: bool) -> Tensor:
        scaled_tensor = tensor1 * GLOBAL_SCALE - count  # global var + free var
        print('GRAPH BREAK', end='')
        ret = ops.matmul(scaled_tensor, tensor2) + outer_tensor  # free var
        ret = ret + config['bias']

        if len(dims) > 2:
            ret = ret.reshape(dims)
            print('GRAPH BREAK', end='')
            ret += 1

        for val in values:
            ret = ret + ops.mean(val)
        return ret * scale

    new_config = {
        'bias': params['bias'] * 2,
        'scale': params['scale'] * 1.5
    }

    new_dims = sizes + (1,)
    if count > 5:
        scale_factor = 2.0
    else:
        scale_factor = 1.0

    print('GRAPH BREAK', end='')
    result = f3(input_tensor,
                weights,
                scale_factor,
                new_config,
                new_dims,
                tensors_list,
                True)

    return result, new_config, new_dims


def f1(x: Tensor,
       y: Tensor,
       batch_size: int,
       shape: tuple,
       config: dict,
       tensor_array: list) -> Tensor:
    intermediate = x - ops.add(y, GLOBAL_TENSOR)
    print('GRAPH BREAK', end='')
    new_params = {
        'bias': 0.5,
        'scale': config['learning_rate']
    }

    result, updated_config, dims = f2(intermediate,
                                      y,
                                      new_params,
                                      shape,
                                      batch_size,
                                      tensor_array)
    print('GRAPH BREAK', end='')
    return result * updated_config['scale']


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_many_params_and_many_alive_locals_and_free_vars():
    """
    Feature: test graph break in call_function.
    Description: param is dict, and it is alive local.
    Expectation: The result of PIJit is same as pynative.
    """

    x = ops.rand(4, 4)
    y = ops.rand(4, 4)
    batch_size = 8
    shape = (2, 8)
    config = {'learning_rate': 0.001}
    tensor_array = [ops.rand(2, 2) for _ in range(3)]

    o1 = f1(x, y, batch_size, shape, config, tensor_array)

    compiled_f1 = jit(f1, mode='PIJit', jit_config=jit_cfg)
    o2 = compiled_f1(x, y, batch_size, shape, config, tensor_array)

    match_array(o1, o2, error=7)
    assert_graph_break_count(compiled_f1, 1)
