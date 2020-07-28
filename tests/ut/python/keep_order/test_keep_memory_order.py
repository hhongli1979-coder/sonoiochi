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
import mindspore.ops.functional as F
from mindspore import Parameter, ParameterTuple
from mindspore.common import dtype as mstype
from mindspore.common.initializer import initializer
from mindspore.common.tensor import Tensor
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.ops import Primitive

context.set_context(mode=context.GRAPH_MODE)
context.set_context(save_graphs=True)


tensor_add = P.TensorAdd()
scala_add = Primitive('scalar_add')
add = C.MultitypeFuncGraph('add')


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


class Net2(nn.Cell):
    def __init__(self):
        super(Net2, self).__init__()
        self.Assign = P.Assign()
        self.Add = P.TensorAdd()
        self.Sub = P.Sub()
        self.weight = Parameter(initializer(1, [1], ms.int32), name="w")
        self.bias = Parameter(initializer(1, [1], ms.int32), name="b")

    def construct(self, x, y): 
        out = self.Assign(self.weight, x)
        out1 = self.Add(out, self.weight)
        out2 = self.Sub(y, self.bias)
        out3 = self.Assign(self.weight, out2)
        out4 = self.Add(out1, out3)
        return out4


class Net3(nn.Cell):
    def __init__(self):
        super(Net3, self).__init__()
        self.Assign = P.Assign()
        self.Sub = P.Sub()
        self.weight = Parameter(initializer(1, [1], ms.int32), name="w")
        self.bias = Parameter(initializer(1, [1], ms.int32), name="b")

    def construct(self, x): 
        out = self.Assign(self.weight, x)
        out1 = add(self.weight, self.weight)
        out2 = self.Sub(out, self.bias)
        out3 = self.Assign(self.weight, out2)
        out4 = self.Sub(out1, out3)
        return out4


assign = P.Assign()
sub = P.Sub()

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


class Net4(nn.Cell):
    def __init__(self):
        super(Net4, self).__init__()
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


def test_assign_1():
    context.set_context(mode=context.GRAPH_MODE)
    net = Net1()
    net.add_flags(has_effect=True)
    x = Tensor(np.ones([1]).astype(np.int32) * 100)

    print("MyPrintResult dataX:", x)
    result = net(x, x)
    print("MyPrintResult data::", result)


def test_assign_2():
    context.set_context(mode=context.GRAPH_MODE)
    net = Net2()
    net.add_flags(has_effect=True)
    x = Tensor(np.ones([1]).astype(np.int32) * 100)

    print("MyPrintResult dataX:", x)
    result = net(x, x)
    print("MyPrintResult data::", result)


def test_assign_3():
    context.set_context(mode=context.GRAPH_MODE)
    net = Net3()
    net.add_flags(has_effect=True)
    x = Tensor(np.ones([1]).astype(np.int32) * 100)

    print("MyPrintResult dataX:", x)
    result = net(x)
    print("MyPrintResult data::", result)


def test_assign_4():
    context.set_context(mode=context.GRAPH_MODE)
    net = Net4()
    net.add_flags(has_effect=True)
    x = Tensor(np.ones([1]).astype(np.int32) * 100)

    print("MyPrintResult dataX:", x)
    result = net(x)
    print("MyPrintResult data::", result)


class TrainStepWrap(nn.Cell):
    """
    TrainStepWrap definition
    """

    def __init__(self, network):
        super(TrainStepWrap, self).__init__()
        self.network = network
        self.network.set_train()
        self.weights = ParameterTuple(network.trainable_params())
        self.optimizer = nn.Momentum(self.weights, 0.1, 0.9)
        self.grad = C.GradOperation('grad', get_by_list=True)

    def construct(self, x, label):
        weights = self.weights
        grads = self.grad(self.network, weights)(x, label)
        return self.optimizer(grads)


class NetWithLossClass(nn.Cell):
    """
    NetWithLossClass definition
    """

    def __init__(self, network):
        super(NetWithLossClass, self).__init__(auto_prefix=False)
        self.loss = nn.SoftmaxCrossEntropyWithLogits()
        self.network = network

    def construct(self, x, label):
        predict = self.network(x)
        return self.loss(predict, label)


def train_step_with_loss_warp(network):
    return TrainStepWrap(NetWithLossClass(network))


class LeNet5(nn.Cell):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, pad_mode='valid')
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
        self.fc1 = nn.Dense(16 * 5 * 5, 120)
        self.fc2 = nn.Dense(120, 84)
        self.fc3 = nn.Dense(84, 10)
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = P.Flatten()

    def construct(self, x):
        x = self.max_pool2d(self.relu(self.conv1(x)))
        x = self.max_pool2d(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def test_optimizer():
    class LeNet(nn.Cell):
        def __init__(self):
            super(LeNet, self).__init__()
            self.conv1 = nn.Conv2d(1, 6, 5, pad_mode='valid')
            self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
            self.relu = nn.ReLU()
            self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)

        def construct(self, x):
            x = self.max_pool2d(self.relu(self.conv1(x)))
            x = self.max_pool2d(self.relu(self.conv2(x)))
            return x

    predict = Tensor(np.ones([1, 1, 32, 32]).astype(np.float32))
    label = Tensor(np.zeros([1, 16, 5, 5]).astype(np.float32))
    net = train_step_with_loss_warp(LeNet())
    #net.add_flags(has_effect=True)
    net(predict, label)

