# Copyright 2020 Huawei Technologies Co., Ltd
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
import numpy as np

import mindspore as ms
import mindspore.context as context
from mindspore.common.api import ms_function
import mindspore.nn as nn
from mindspore import Parameter
from mindspore.common.initializer import initializer
from mindspore.common.tensor import Tensor
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.ops import Primitive

context.set_context(mode=context.GRAPH_MODE, save_graphs=True)

tensor_add = P.TensorAdd()
scala_add = Primitive('scalar_add')
add = C.MultitypeFuncGraph('add')
assign = P.Assign()
sub = P.Sub()


@add.register("Number", "Number")
def add_scala(x, y):
    return scala_add(x, y)


@add.register("Tensor", "Tensor")
def add_tensor(x, y):
    return tensor_add(x, y)


class Net1(nn.Cell):
    def __init__(self):
        super(Net1, self).__init__()
        self.Assign = P.Assign()
        self.Add = P.TensorAdd()
        self.Sub = P.Sub()
        self.weight = Parameter(initializer(1, [1], ms.int32), name="w")

    def construct(self, x, y):
        out = self.Assign(self.weight, x)
        out1 = self.Add(out, self.weight)
        out2 = self.Sub(y, self.weight)
        out3 = self.Assign(self.weight, out2)
        out4 = self.Add(out1, out3)
        return out4


@ms_function
def mainf(x, y):
    out1 = tensor_add(x, y)
    out2 = sub(out1, y)
    out3 = sub(x, y)
    out4 = tensor_add(out3, y)
    return add(out2, out4)


class mainf_net(nn.Cell):
    def __init__(self):
        super(mainf_net, self).__init__()
        self.w1 = Parameter(initializer(1, [1], ms.int32), name="w1")

    def construct(self, x, y):
        out = assign(self.w1, x)
        out1 = tensor_add(out, y)
        out2 = sub(y, self.w1)
        out3 = assign(self.w1, out2)
        out4 = tensor_add(out1, out3)
        return add(out4, y)


class Net2(nn.Cell):
    def __init__(self):
        super(Net2, self).__init__()
        self.Assign = P.Assign()
        self.Sub = P.Sub()
        self.weight = Parameter(initializer(1, [1], ms.int32), name="w")
        self.bias = Parameter(initializer(1, [1], ms.int32), name="b")
        self.test_net = mainf_net()

    def construct(self, x):
        out = self.Assign(self.weight, x)
        out1 = self.test_net(self.weight, self.weight)
        out2 = self.Sub(out, self.bias)
        out3 = self.Assign(self.weight, out2)
        out4 = self.Sub(out1, out3)
        return out4


def test_assign_top():
    context.set_context(mode=context.GRAPH_MODE)
    net = Net1()
    net.add_flags(has_effect=True)
    x = Tensor(np.ones([1]).astype(np.int32) * 100)

    print("MyPrintResult dataX:", x)
    result = net(x, x)
    print("MyPrintResult data::", result)


def test_assign_nest():
    context.set_context(mode=context.GRAPH_MODE)
    net = Net2()
    net.add_flags(has_effect=True)
    x = Tensor(np.ones([1]).astype(np.int32) * 100)

    print("MyPrintResult dataX:", x)
    result = net(x)
    print("MyPrintResult data::", result)
