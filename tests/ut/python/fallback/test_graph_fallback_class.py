# Copyright 2022 Huawei Technologies Co., Ltd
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
""" test graph fallback """
import pytest
import numpy as np

import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore import Tensor, context

context.set_context(mode=context.GRAPH_MODE)


def test_fallback_self_attr():
    """
    Feature: JIT Fallback
    Description: Test self.attr in graph.
    Expectation: No exception.
    """
    class Network(nn.Cell):
        def __init__(self):
            super(Network, self).__init__()
            self.dim = 1

        def construct(self, x):
            batch = x.shape[0]
            one = Tensor(np.ones([batch, self.dim]), mstype.float32)
            return one * x

    net = Network()
    x = Tensor([1, 2], mstype.float32)
    out = net(x)
    expect = np.array([[1., 2.], [1., 2.]])
    assert np.allclose(out.asnumpy(), expect, 1.e-2, 1.e-2)


def test_fallback_self_attr_fn():
    """
    Feature: JIT Fallback
    Description: Test self.attr in graph.
    Expectation: No exception.
    """
    class Network(nn.Cell):
        def __init__(self, fn):
            super(Network, self).__init__()
            self.fn = fn

        def construct(self):
            x = np.array([1, 2, 3])
            y = np.array([3, 4, 5])
            out = Tensor(self.fn(x, y))
            return out

    def fn(x, y):
        return x + y

    net = Network(fn)
    out = net()
    expect = np.array([4, 6, 8])
    assert np.all(out.asnumpy() == expect)


def test_fallback_self_attr_attr():
    """
    Feature: JIT Fallback
    Description: Test self.attr in graph.
    Expectation: No exception.
    """
    class Network(nn.Cell):
        def __init__(self):
            super(Network, self).__init__()
            self.value = [2, 2, 3]

        def construct(self):
            x = np.array(self.value.count(2))
            return Tensor(x)

    net = Network()
    out = net()
    assert out == 2


def test_fallback_self_method():
    """
    Feature: JIT Fallback
    Description: Test self.method in graph.
    Expectation: No exception.
    """
    class Network(nn.Cell):
        def construct(self):
            x = np.array([1, 2, 3])
            y = np.array([3, 4, 5])
            out = Tensor(self.fn(x, y))
            return out

        def fn(self, x, y):
            return x + y

    net = Network()
    out = net()
    expect = np.array([4, 6, 8])
    assert np.all(out.asnumpy() == expect)


@pytest.mark.skip(reason='Not support in graph jit fallback feature yet')
def test_fallback_self_method_tensor():
    """
    Feature: JIT Fallback
    Description: Test self.method in graph.
    Expectation: No exception.
    """
    class Network(nn.Cell):
        def construct(self):
            x = np.array([1, 2, 3])
            y = np.array([3, 4, 5])
            z = self.fn(x, y)
            out = Tensor(z)
            return out

        def fn(self, x, y):
            return x + y

    net = Network()
    out = net()
    print(out)


def test_fallback_class_attr():
    """
    Feature: JIT Fallback
    Description: Test user-defined class attributes in graph.
    Expectation: No exception.
    """
    class InnerNet:
        def __init__(self):
            self.number = 1

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.inner_net = InnerNet()

        def construct(self):
            out = self.inner_net.number
            return out

    net = Net()
    out = net()
    assert out == 1


def test_fallback_class_in_class_attr():
    """
    Feature: JIT Fallback
    Description: Test user-defined class attributes in graph.
    Expectation: No exception.
    """
    class Inner:
        def __init__(self):
            self.number = 1

    class InnerNet:
        def __init__(self):
            self.inner = Inner()

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.inner_net = InnerNet()

        def construct(self):
            out = self.inner_net.inner.number
            return out

    net = Net()
    out = net()
    assert out == 1


def test_fallback_class_method():
    """
    Feature: JIT Fallback
    Description: Test user-defined class methods in graph.
    Expectation: No exception.
    """
    class InnerNet:
        def add(self, x, y, z):
            return x + y + z

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.inner_net = InnerNet()

        def construct(self):
            out = self.inner_net.add(1, 2, 3)
            return out

    net = Net()
    out = net()
    assert out == 6


def test_fallback_class_as_input_attr():
    """
    Feature: JIT Fallback
    Description: Test user-defined class attributes in graph.
    Expectation: No exception.
    """
    class InnerNet:
        def __init__(self):
            self.number = Tensor(np.array([1, 2, 3]))

    class Net(nn.Cell):
        def __init__(self, net):
            super(Net, self).__init__()
            self.inner_net = net()

        def construct(self):
            out = self.inner_net.number
            return out

    net = Net(InnerNet)
    out = net()
    expect_res = np.array([1, 2, 3])
    assert np.all(out.asnumpy() == expect_res)


def test_fallback_class_as_input_method():
    """
    Feature: JIT Fallback
    Description: Test user-defined class methods in graph.
    Expectation: No exception.
    """
    class InnerNet:
        def add(self, x, y, z):
            return x + y + z

    class Net(nn.Cell):
        def __init__(self, net):
            super(Net, self).__init__()
            self.inner_net = net()

        def construct(self):
            out = self.inner_net.add(1, 2, 3)
            return out

    net = Net(InnerNet)
    out = net()
    assert out == 6


def test_fallback_class_attr_as_input():
    """
    Feature: JIT Fallback
    Description: Test user-defined class attributes in graph.
    Expectation: No exception.
    """
    class InnerNet:
        def __init__(self):
            self.number = 1

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.num = InnerNet().number

        def construct(self):
            out = self.num
            return out

    net = Net()
    out = net()
    assert out == 1


def test_fallback_class_method_as_input():
    """
    Feature: JIT Fallback
    Description: Test user-defined class methods in graph.
    Expectation: No exception.
    """
    class InnerNet:
        def add(self, x, y, z):
            return x + y + z

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.fn = InnerNet().add

        def construct(self):
            out = self.fn(1, 2, 3)
            return out

    net = Net()
    out = net()
    assert out == 6
