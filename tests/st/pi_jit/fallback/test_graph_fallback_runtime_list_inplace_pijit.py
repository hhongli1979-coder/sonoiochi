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
"""Test graph list inplace operation"""
import pytest
import numpy as np

import mindspore.nn as nn
from mindspore import context, ops
from mindspore import Tensor, jit, jit_class
from mindspore.common import mutable


global_list_2 = [1, 2, 3, 4, [3, 4], None]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_global_nested_list_getitem_in_graph():
    """
    Feature: Enable list inplace operation
    Description: List passed as global should not change the python obj
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        return global_list_2[4]

    context.set_context(mode=context.PYNATIVE_MODE)
    res = foo()
    assert id(res) == id(global_list_2[4])


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_global_nested_list_return_in_graph_2():
    """
    Feature: Enable list inplace operation
    Description: List passed as global should not change the python obj
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        return global_list_2, global_list_2[4]

    context.set_context(mode=context.PYNATIVE_MODE)
    res = foo()
    assert len(res) == 2
    assert id(res[0]) == id(global_list_2)
    assert id(res[1]) == id(global_list_2[4])


global_list_3 = [1, 2, 3, (4, [3, 4])]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_global_nested_list_getitem_in_graph_2():
    """
    Feature: Enable list inplace operation
    Description: List passed as global should not change the python obj
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        return global_list_3[3][1]

    context.set_context(mode=context.PYNATIVE_MODE)
    res = foo()
    assert id(res) == id(global_list_3[3][1])


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_global_nested_list_return_in_graph_3():
    """
    Feature: Enable list inplace operation
    Description: List passed as global should not change the python obj
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        return global_list_3, global_list_3[3][1]

    context.set_context(mode=context.PYNATIVE_MODE)
    res = foo()
    assert len(res) == 2
    assert id(res[0]) == id(global_list_3)
    assert id(res[1]) == id(global_list_3[3][1])


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_return_local_list():
    """
    Feature: Enable list inplace operation
    Description: List create inside graph should be converted to PyExecute.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(a, b):
        x = [1, 2, 3, a, b]
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    input_a = Tensor([1])
    input_b = 2
    ret = foo(input_a, input_b)
    assert isinstance(ret, list)
    assert ret == [1, 2, 3, Tensor([1]), 2]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_return_local_list_2():
    """
    Feature: Enable list inplace operation
    Description: List create inside graph should be converted to PyExecute.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(a, b):
        x = [1, 2, 3, a, b]
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    input_a = Tensor([1])
    input_b = [1, 2]
    ret = foo(input_a, input_b)
    assert isinstance(ret, list)
    assert ret == [1, 2, 3, Tensor([1]), [1, 2]]


global_list_4 = [1, 2]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_return_local_list_3():
    """
    Feature: Enable list inplace operation
    Description: List create inside graph should be converted to PyExecute.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(a):
        x = [1, 2, 3, a, global_list_4]
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    input_a = Tensor([1])
    ret = foo(input_a)
    assert isinstance(ret, list)
    assert ret == [1, 2, 3, Tensor([1]), [1, 2]]
    assert id(ret[4]) == id(global_list_4)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_return_local_list_4():
    """
    Feature: Enable list inplace operation
    Description: List create inside graph should be converted to PyExecute.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(a, b):
        x = [1.0, 2, 3.0, a, b]
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    input_a = Tensor([1])
    input_b = 2
    ret = foo(input_a, input_b)
    assert isinstance(ret, list)
    assert ret == [1.0, 2, 3.0, Tensor([1]), 2]


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_return_local_list_5():
    """
    Feature: Enable list inplace operation
    Description: List create inside graph should be converted to PyExecute.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(a, b):
        x = [1.0, 2, 3.0, a, b]
        return (x,)

    context.set_context(mode=context.PYNATIVE_MODE)
    input_a = Tensor([1])
    input_b = 2
    ret = foo(input_a, input_b)
    assert isinstance(ret, tuple)
    assert len(ret) == 1
    assert isinstance(ret[0], list)
    assert ret[0] == [1.0, 2, 3.0, Tensor([1]), 2]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_reverse():
    """
    Feature: list reverse.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        global_list_for_reverse.reverse()
        return global_list_for_reverse

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert id(out) == id(global_list_for_reverse)
    assert out == [4, 3, 2, 1]


global_list_for_reverse_2 = [Tensor([1, 2, 3]), Tensor([1, 2])]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_reverse_2():
    """
    Feature: list reverse.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        global_list_for_reverse_2.reverse()
        return global_list_for_reverse_2

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert id(out) == id(global_list_for_reverse_2)
    assert isinstance(out, list)
    assert len(out) == 2
    assert np.all(out[0].asnumpy() == np.array([1, 2]))
    assert np.all(out[1].asnumpy() == np.array([1, 2, 3]))


global_list_for_reverse_3 = ["1", np.array([1, 2, 3]), [1, 2], Tensor([1, 2, 3])]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_reverse_3():
    """
    Feature: list reverse.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        global_list_for_reverse_3.reverse()
        return global_list_for_reverse_3

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert id(out) == id(global_list_for_reverse_3)
    assert isinstance(out, list)
    assert len(out) == 4
    assert np.all(out[0].asnumpy() == np.array([1, 2, 3]))
    assert out[1] == [1, 2]
    assert np.all(out[2] == np.array([1, 2, 3]))
    assert out[3] == "1"


global_list_for_reverse_4 = [[1, 2], [3, 4]]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_reverse_element():
    """
    Feature: list reverse.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = global_list_for_reverse_4[0]
        x.reverse()
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert id(out) == id(global_list_for_reverse_4[0])
    assert out == [2, 1]
    assert global_list_for_reverse_4 == [[2, 1], [3, 4]]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_reverse_local_list():
    """
    Feature: list reverse.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = [[1, 2, 3], [4, 5]]
        y = x[0]
        y.reverse()
        return x, y

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert isinstance(out, tuple)
    assert len(out) == 2
    assert out[0] == [[3, 2, 1], [4, 5]]
    assert out[1] == [3, 2, 1]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_reverse_local_list_2():
    """
    Feature: list reverse.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = [[1, 2, 3], [4, 5]]
        y = x[0]
        y.reverse()
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert out == [[3, 2, 1], [4, 5]]


global_list_for_pop = [1, 2, 3, 4]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_pop():
    """
    Feature: list pop.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = global_list_for_pop.pop()
        return x, global_list_for_pop

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert isinstance(out, tuple)
    assert len(out) == 2
    assert out[0] == 4
    assert out[1] == [1, 2, 3]
    assert id(out[1]) == id(global_list_for_pop)


global_list_for_pop_2 = [1, [2, 3], "4"]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_pop_2():
    """
    Feature: list pop.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = global_list_for_pop_2.pop()
        return x, global_list_for_pop_2

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert isinstance(out, tuple)
    assert len(out) == 2
    assert out[0] == "4"
    assert out[1] == [1, [2, 3]]
    assert id(out[1]) == id(global_list_for_pop_2)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_pop_local():
    """
    Feature: list pop.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = [[1, 2, 3], 4, 5]
        y = x[0]
        z = y.pop()
        return x, y, z

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert isinstance(out, tuple)
    assert len(out) == 3
    assert out[0] == [[1, 2], 4, 5]
    assert out[1] == [1, 2]
    assert out[2] == 3


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_pop_local_2():
    """
    Feature: list pop.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = ([1, 2, 3], 4, 5)
        y = x[0]
        z = y.pop()
        return x, y, z

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert isinstance(out, tuple)
    assert len(out) == 3
    assert out[0] == ([1, 2], 4, 5)
    assert out[1] == [1, 2]
    assert out[2] == 3


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_pop_local_3():
    """
    Feature: list pop.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = [[1, 2, 3], 4, 5]
        y = x[0]
        y.pop()
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert out == [[1, 2], 4, 5]


global_list_for_pop_extend = [1, 2, 3, 4]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_extend():
    """
    Feature: list extend.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        global_list_for_pop_extend.extend([1, 2, 3])
        return global_list_for_pop_extend

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert out == [1, 2, 3, 4, 1, 2, 3]
    assert id(out) == id(global_list_for_pop_extend)


global_list_for_pop_extend_2 = [1, 2, 3, 4]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_extend_no_return():
    """
    Feature: list extend.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        global_list_for_pop_extend_2.extend([1, 2, 3])

    context.set_context(mode=context.PYNATIVE_MODE)
    foo()
    assert global_list_for_pop_extend_2 == [1, 2, 3, 4, 1, 2, 3]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_extend_local_list():
    """
    Feature: list extend.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = [0, [1, 2, 3], 4, 5]
        y = x[1]
        y.extend(("a", 1))
        return x, y

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert isinstance(out, tuple)
    assert len(out) == 2
    assert out[0] == [0, [1, 2, 3, "a", 1], 4, 5]
    assert out[1] == [1, 2, 3, "a", 1]


global_list_for_pop_insert = [1, 2, 3, 4]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_insert():
    """
    Feature: list insert.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        global_list_for_pop_insert.insert(-2, [1, 2, 3])
        return global_list_for_pop_insert

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert out == [1, 2, [1, 2, 3], 3, 4]
    assert id(out) == id(global_list_for_pop_insert)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_insert_local_list():
    """
    Feature: list extend.
    Description: support list reverse.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = [0, [1, 2, 3], 4, 5]
        y = x[1]
        y.insert(0, ("a", "b"))
        return x, y

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert isinstance(out, tuple)
    assert len(out) == 2
    assert out[0] == [0, [("a", "b"), 1, 2, 3], 4, 5]
    assert out[1] == [("a", "b"), 1, 2, 3]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_reverse_with_variable():
    """
    Feature: list inplace ops.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(a, b):
        x = [a, b]
        x.reverse()
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])
    out = foo(a, b)
    assert isinstance(out, list)
    assert len(out) == 2
    assert np.all(out[0].asnumpy() == np.array([4, 5, 6]))
    assert np.all(out[1].asnumpy() == np.array([1, 2, 3]))


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_reverse_with_variable_2():
    """
    Feature: list inplace ops.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = mutable([1, 2, 3])
        x.reverse()
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert out == [3, 2, 1]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_reverse_with_variable_3():
    """
    Feature: list inplace ops.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(x):
        x.reverse()
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    x = mutable([1, 2, 3])
    out = foo(x)
    assert out == [3, 2, 1]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_dynamic_len_list_inplace_op():
    """
    Feature: dynamic length list do not run inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = [2, 5, 6, 7]
        y = mutable(2)
        x = mutable(x, True)
        x[y] = 1
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert out == [2, 5, 1, 7]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_dynamic_len_list_inplace_op_2():
    """
    Feature: dynamic length list do not run inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(a):
        x = [1, 2, 3, 4]
        y = x[a::]
        return y

    context.set_context(mode=context.PYNATIVE_MODE)
    input_index = Tensor(2)
    out = foo(input_index)
    assert out == [3, 4]


global_list_all_str = ['a', 'b', 'c']


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_all_str():
    """
    Feature: dynamic length list do not run inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        global_list_all_str.extend(['d', 'e'])
        return global_list_all_str

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert id(out) == id(global_list_all_str)
    assert global_list_all_str == ['a', 'b', 'c', 'd', 'e']


global_tuple_with_list_all_str = (['a', 'b', 'c'], 1, 2)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_all_str_2():
    """
    Feature: dynamic length list do not run inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        x = global_tuple_with_list_all_str[0]
        x.extend(['d', 'e'])
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    out = foo()
    assert id(global_tuple_with_list_all_str[0]) == id(out)
    assert global_tuple_with_list_all_str == (['a', 'b', 'c', 'd', 'e'], 1, 2)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_graph_input():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(x):
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    x = [1, 2, 3, 4]
    ret = foo(x)
    assert id(x) == id(ret)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_graph_input_2():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(x):
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    x = ([1, 2, 3, 4], 2, 3)
    ret = foo(x)
    assert id(x[0]) == id(ret[0])


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_graph_input_4():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(x):
        x.reverse()
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    x = [1, 2, 3, 4]
    ret = foo(x)
    assert id(ret) == id(x)
    assert x == [4, 3, 2, 1]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_graph_input_5():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(x):
        x.reverse()

    context.set_context(mode=context.PYNATIVE_MODE)
    x = [1, 2, 3, 4]
    foo(x)
    assert x == [4, 3, 2, 1]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_graph_input_6():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(x):
        y = x[0]
        y.reverse()
        return y

    context.set_context(mode=context.PYNATIVE_MODE)
    x = ([1, 2, 3, 4], 2, 3)
    ret = foo(x)
    assert id(x[0]) == id(ret)
    assert x == ([4, 3, 2, 1], 2, 3)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_attribute():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """

    class Net(nn.Cell):
        def __init__(self, x):
            super(Net, self).__init__()
            self.x = x

        context.set_context(mode=context.PYNATIVE_MODE)
        def construct(self):
            return self.x

    x = [1, 2, 3, 4]
    net = Net(x)
    ret = net()
    assert id(x) == id(ret)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_attribute_2():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """

    class Net(nn.Cell):
        def __init__(self, x):
            super(Net, self).__init__()
            self.x = x

        context.set_context(mode=context.PYNATIVE_MODE)
        def construct(self):
            self.x.reverse()
            return self.x

    x = [1, 2, 3, 4]
    net = Net(x)
    ret = net()
    assert ret == [4, 3, 2, 1]
    assert id(x) == id(ret)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_attribute_3():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """

    class Net(nn.Cell):
        def __init__(self, x):
            super(Net, self).__init__()
            self.x = x

        context.set_context(mode=context.PYNATIVE_MODE)
        def construct(self):
            return self.x[0]

    x = ([1, 2, 3, 4], 5, 6)
    net = Net(x)
    ret = net()
    assert id(x[0]) == id(ret)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_attribute_of_jit_class():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit_class
    class AttrClass():
        def __init__(self, x):
            self.attr = x

    class Net(nn.Cell):
        def __init__(self, x):
            super(Net, self).__init__()
            self.x = x

        @jit(mode="PIJit")
        def construct(self):
            return self.x.attr

    context.set_context(mode=context.PYNATIVE_MODE)
    x = [1, 2, 3, 4]
    obj = AttrClass(x)
    net = Net(obj)
    ret = net()
    assert id(x) == id(ret)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_attribute_of_jit_class_2():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit_class
    class AttrClass():
        def __init__(self, x):
            self.attr = x

    class Net(nn.Cell):
        def __init__(self, x):
            super(Net, self).__init__()
            self.x = x

        @jit(mode="PIJit")
        def construct(self):
            self.x.attr.reverse()

    context.set_context(mode=context.PYNATIVE_MODE)
    x = [1, 2, 3, 4]
    obj = AttrClass(x)
    net = Net(obj)
    net()
    assert x == [4, 3, 2, 1]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_attribute_of_jit_class_3():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit_class
    class AttrClass():
        def __init__(self, x):
            self.attr = x

    class Net(nn.Cell):
        def __init__(self, x):
            super(Net, self).__init__()
            self.x = x

        @jit(mode="PIJit")
        def construct(self):
            self.x.attr.reverse()
            return self.x.attr

    context.set_context(mode=context.PYNATIVE_MODE)
    x = [1, 2, 3, 4]
    obj = AttrClass(x)
    net = Net(obj)
    ret = net()
    assert ret == [4, 3, 2, 1]
    assert id(x) == id(ret)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_attribute_of_jit_class_4():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    class ListNet(nn.Cell):
        def __init__(self, obj):
            super().__init__()
            self.obj = obj

        @jit(mode="PIJit")
        def construct(self):
            y = self.obj.pop()
            self.obj.pop(1)
            z = self.obj.pop(-1)
            return self.obj, y, z

    context.set_context(mode=context.PYNATIVE_MODE)
    obj = [1, 2, Tensor([3]), "x", (3, 4, 5)]
    x, y, _ = ListNet(obj)()
    assert id(obj) == id(x)
    assert y == (3, 4, 5)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_stub_tensor():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self, x):
            super(Net, self).__init__()
            self.x = x

        @jit(mode="PIJit")
        def construct(self, index):
            return self.x[index]

    context.set_context(mode=context.PYNATIVE_MODE)
    x = [ops.add(Tensor(1), 1), ops.add(Tensor(2), 2)]
    index = Tensor(0)
    net = Net(x)
    ret = net(index)
    assert ret == Tensor(2)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_any_input():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(m):
        x = [[2], [3], [4], [5]]
        x.pop()
        x.extend(m[Tensor([1])])
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    ret = foo([[1], [2], [3], [4]])
    assert ret == [[2], [3], [4], 2]


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_any_input_2():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(m):
        x = [[2], [3], [4], [5]]
        while x[1] < [4]:
            x.extend([[2]])
            x.insert(2, [6])
            x.reverse()
            x.pop()
            x.extend(m[Tensor(1)])
        return x

    context.set_context(mode=context.PYNATIVE_MODE)
    ret = foo([[1], [2], [3], [4]])
    assert ret == [[2], [5], [4], [6], [3], 2]


empty_global_list_2 = []


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_empty_list_2():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        empty_global_list_2.extend([3, 4])
        return empty_global_list_2

    context.set_context(mode=context.PYNATIVE_MODE)
    ret = foo()
    assert ret == [3, 4]
    assert id(ret) == id(empty_global_list_2)


empty_global_list_3 = []


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_inplace_with_empty_list_3():
    """
    Feature: Enable list used as graph input do inplace operation.
    Description: support list inplace ops.
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo():
        for i in range(3):
            empty_global_list_3.extend([i,])
        return empty_global_list_3

    context.set_context(mode=context.PYNATIVE_MODE)
    ret = foo()
    assert ret == [0, 1, 2]
    assert id(ret) == id(empty_global_list_3)
