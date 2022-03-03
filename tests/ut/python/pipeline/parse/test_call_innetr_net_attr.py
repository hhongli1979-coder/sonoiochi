# Copyright 2021 Huawei Technologies Co., Ltd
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
""" test call inner net attr"""
import numpy as np
import mindspore
import mindspore.nn as nn
from mindspore import Tensor, Parameter, ops
from mindspore import context
from mindspore.ops import composite as C
from _pytest.capture import capsys
import pytest

context.set_context(mode=context.GRAPH_MODE)

class InnerInNet(nn.Cell):
    def __init__(self, init_data, const):
        super(InnerInNet, self).__init__()
        self.weight = Parameter(init_data, name="weight_s")
        self.t = init_data
        self.const = const

    def construct(self, input_x):
        print(1000008)
        print(input_x)
        print(1000009)
        print(self.t)

        return input_x * self.t



class InnerNet(nn.Cell):
    def __init__(self, init_data, const):
        super(InnerNet, self).__init__()
        self.inner_in_net = InnerInNet(init_data, const)
        self.t = init_data
        self.const = const

    def construct(self, input_x):
        print(1000006)
        print(self.inner_in_net.t)
        my_x1 = self.inner_in_net(input_x)
        print(1000007)
        print(my_x1)

        return self.inner_in_net.t + my_x1



class Net(nn.Cell):
    def __init__(self, init_data, const):
        super(Net, self).__init__()
        self.inner_net = InnerNet(init_data, const)
        self.x = Tensor(np.ones((2, 3)) * 5)
        self.y = Tensor(np.ones((2, 3)) * 6)
        self.const = const
        self.weight = Parameter(init_data, name="weight_s")

    def construct(self, input_x, input_y):
        print(1000003)
        print(self.inner_net.t)
        print(1000004)
        print(self.y)
        my_x1 = self.inner_net(self.x)
        print(1000005)
        print(my_x1)

        # return self.inner_net.t + my_x1 - self.y
        return self.inner_net.t, self.y, my_x1



class OuterMostNet(nn.Cell):
    def __init__(self, init_data, const):
        super(OuterMostNet, self).__init__()
        self.net = Net(init_data, const)

    def construct(self, input_x, input_y):
        return self.net.inner_net.inner_in_net.t


class GradNet(nn.Cell):
    def __init__(self, net):
        super(GradNet, self).__init__()
        self.forward_net = net
        self.sens = Tensor(np.ones((2, 2), np.float32) * 5)
        self.grad_all = C.GradOperation(get_all=True)

    def construct(self, input_x, input_y):
        return self.grad_all(self.forward_net)(input_x, input_y)


def my_inner_net_attr():
    input_x = Tensor(np.ones((2, 3)) * 2)
    input_y = Tensor(np.ones((2, 3)) * 3)
    init_data = Tensor(np.ones((2, 3)) * 4)

    print(1000001)
    print(init_data)

    test_const_net = Net(init_data, True)

    ret, net_self_y, net_my_x1  = test_const_net(input_x, input_y)
    print(1000002)
    print(ret)
    print(net_self_y)
    print(net_my_x1)

    expect = -1.8 * np.ones((2, 3))
    assert np.allclose(ret.asnumpy(), expect)

def always_print(capsys):
    with capsys.disabled():
        my_inner_net_attr()

def test_inner_net_attr(capsys):
    always_print(capsys)