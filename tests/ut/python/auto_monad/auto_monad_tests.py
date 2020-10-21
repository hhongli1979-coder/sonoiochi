# Copyright 2019 Huawei Technologies Co., Ltd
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
# ==============================================================================
import numpy as np
import mindspore as ms
import mindspore.ops.operations as op
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore import context
from mindspore import Tensor
from mindspore.nn import Cell

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class Print(Cell):
    def __init__(self):
        super().__init__()
        self.print = op.Print()

    def construct(self, x, y):
        self.print("print_x:", x, "print_y:", y)
        return x


def test_print():
    print(" ------- test_print start!")
    input_x = Tensor(np.arrary([3, 0], np.float32))
    input_y = Tensor(np.arrary([4, 0], np.float32))

    net = Print()
    out = net(input_x, input_y)
    print("test_print out:", out)
    print(" ------- test_print end!")


class Add_Print(Cell):
    def __init__(self):
        super().__init__()
        self.add = op.TensorAdd()
        self.print = op.Print()

    def construct(self, x, y):
        x = self.add(x, y)
        self.print("print_x:", x, "print_y:", y)
        return x


def test_add_print():
    print(" ------- test_add_print start!")
    input_x = Tensor(3, dtype=ms.int32)
    input_y = Tensor(4, dtype=ms.int32)
    expect = Tensor(7, dtype=ms.int32)
    net = Add_Print()
    out = net(input_x, input_y)
    print("test_add_print out:", out)
    assert out == expect
    print(" ------- test_add_print end!")


class Assign(Cell):
    def __init__(self):
        super().__init__()
        self.assign = op.Assign()
        self.para = Parameter(Tensor(1, dtype=ms.int32), name='para')

    def construct(self, value):
        self.para = value
        return self.para


def test_assign():
    print(" ------- test_assign start!")
    input_x = Tensor(3, dtype=ms.int32)
    net = Assign()
    out = net(input_x)
    print("test_assign out:", out)
    assert out == input_x
    print(" ------- test_assign end!")


# issue I1SIZ8
class AssignOp(Cell):
    def __init__(self):
        super(AssignOp, self).__init__()
        self.assign = op.Assign()
        self.b = Parameter(initializer(1, [5], ms.float32), name="global_step")

    def construct(self, w):
        self.b = w
        return self.b


def test_implicit_dtype_cast_equal_by_operator_assignop():
    print(" ------- test_implicit_dtype_cast_equal_by_operator_assignop start!")
    input_data = Tensor(np.ones([5]).astype(np.int32))
    net = AssignOp()
    out = net(input_data)
    print("test_implicit_dtype_cast_equal_by_operator_assignop input_data:", input_data)
    print("test_implicit_dtype_cast_equal_by_operator_assignop out:", out)
    assert out.dtype == ms.float32
    print(" ------- test_implicit_dtype_cast_equal_by_operator_assignop end!")


class Assign_Print(Cell):
    def __init__(self):
        super().__init__()
        self.print = op.Print()
        self.assign = op.Assign()
        self.para = Parameter(Tensor(1, dtype=ms.int32), name='para')

    def construct(self, value):
        self.print("self.para:", self.para)
        self.para = value
        self.print("self.para:", self.para)
        return self.para


def test_assign_print():
    print(" ------- test_assign_print start!")
    input_x = Tensor(3, dtype=ms.int32)
    net = Assign_Print()
    out = net(input_x)
    print("test_assign_print out:", out)
    assert out == input_x
    print(" ------- test_assign_print end!")


class Assign_Add_Print(Cell):
    def __init__(self):
        super().__init__()
        self.print = op.Print()
        self.add = op.TensorAdd()
        self.assign = op.Assign()
        self.para = Parameter(Tensor(1, dtype=ms.int32), name='para')

    def construct(self, x, y):
        self.print("self.para:", self.para)
        self.para = x
        self.print("self.para:", self.para)
        x = self.add(self.para, y)
        return x


def test_assign_print_add():
    print(" ------- test_assign_print_add start!")
    input_x = Tensor(3, dtype=ms.int32)
    input_y = Tensor(4, dtype=ms.int32)
    expect = Tensor(7, dtype=ms.int32)
    net = Assign_Add_Print()
    out = net(input_x, input_y)
    print("test_assign_print_add out:", out)
    assert out == expect
    print(" ------- test_assign_print_add end!")


# issue I1Q4ND
class Print_While(Cell):
    def __init__(self):
        super().__init__()
        self.print = op.Print()

    def construct(self, input_x, input_y):
        self.print("input_x:", input_x, "input_y:", input_y)
        while input_x < input_y:
            self.print("input_x:", input_x, "input_y:", input_y)
            input_x = input_x + 1
        return input_x


def test_print_while():
    print(" ------- test_print_while start!")
    input_x = Tensor(3, dtype=ms.int32)
    input_y = Tensor(4, dtype=ms.int32)
    net = Print_While()
    out = net(input_x, input_y)
    print("test_print_while out:", out)
    assert out == input_y
    print(" ------- test_print_while end!")


class Print_If(Cell):
    def __init__(self):
        super().__init__()
        self.print = op.Print()

    def construct(self, input_x, input_y):
        self.print("input_x:", input_x, "input_y:", input_y)
        if input_x < input_y:
            self.print("input_x:", input_x, "input_y:", input_y)
            input_x = input_x + 1
        return input_x


def test_print_if():
    print(" ------- test_print_if start!")
    input_x = Tensor(3, dtype=ms.int32)
    input_y = Tensor(4, dtype=ms.int32)
    net = Print_If()
    out = net(input_x, input_y)
    print("test_print_if out:", out)
    assert out == input_y
    print(" ------- test_print_if end!")


class Assign_Print_While(Cell):
    def __init__(self):
        super().__init__()
        self.print = op.Print()
        self.assign = op.Assign()
        self.para = Parameter(Tensor(1, dtype=ms.int32), name='para')

    def construct(self, input_x, input_y):
        self.print("input_x:", input_x, "input_y:", input_y)
        self.para = input_x
        while input_x < input_y:
            input_x = self.para + 1
            self.print("input_x:", input_x, "input_y:", input_y, "self.para:", self.para)
        return input_x


def test_assign_print_while():
    print(" ------- test_assign_print_while start!")
    input_x = Tensor(3, dtype=ms.int32)
    input_y = Tensor(4, dtype=ms.int32)
    net = Assign_Print_While()
    out = net(input_x, input_y)
    print("test_assign_print_while out:", out)
    assert out == input_y
    print(" ------- test_assign_print_while end!")


class Assign_Print_If(Cell):
    def __init__(self):
        super().__init__()
        self.print = op.Print()
        self.assign = op.Assign()
        self.para = Parameter(Tensor(1, dtype=ms.int32), name='para')

    def construct(self, input_x, input_y):
        self.print("input_x:", input_x, "input_y:", input_y)
        self.para = input_x
        if input_x < input_y:
            input_x = self.para + 1
            self.print("input_x:", input_x, "input_y:", input_y, "self.para:", self.para)
        return input_x


def test_assign_print_if():
    print(" ------- test_assign_print_if start!")
    input_x = Tensor(3, dtype=ms.int32)
    input_y = Tensor(4, dtype=ms.int32)
    net = Assign_Print_While()
    out = net(input_x, input_y)
    print("test_assign_print_if out:", out)
    assert out == input_y
    print(" ------- test_assign_print_if end!")
