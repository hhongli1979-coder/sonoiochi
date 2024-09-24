# Copyright 2021-2023 Huawei Technologies Co., Ltd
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
from mindspore import nn
from mindspore import Tensor, Parameter, context, jit
from tests.mark_utils import arg_mark

context.set_context(mode=context.GRAPH_MODE)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'], level_mark='level2', card_mark='onecard',
          essential_mark='unessential')
def test_graph_return_parameter():
    """
    Feature: Check the size of inputs of ZipOperation.
    Description: The inputs of ZipOperation must not be empty.
    Expectation: The size of inputs of ZipOperation must be greater than 0.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.a = Parameter(Tensor([1, 2, 3]))

        @jit
        def construct(self, x):
            return self.a, x + 1

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    ret = net(Tensor([1, 2, 3]))
    assert isinstance(ret, tuple)
    assert isinstance(ret[0], Parameter)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'], level_mark='level2', card_mark='onecard',
          essential_mark='unessential')
def test_graph_return_parameter_2():
    """
    Feature: Check the size of inputs of ZipOperation.
    Description: The inputs of ZipOperation must not be empty.
    Expectation: The size of inputs of ZipOperation must be greater than 0.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.a = Parameter(Tensor([1, 2, 3]))

        @jit
        def construct(self, x):
            return (self.a, 1), x + 1

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    ret = net(Tensor([1, 2, 3]))
    assert isinstance(ret, tuple)
    assert isinstance(ret[0], tuple)
    assert isinstance(ret[0][0], Parameter)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'], level_mark='level2', card_mark='onecard',
          essential_mark='unessential')
def test_graph_return_parameter_of_input():
    """
    Feature: Check the size of inputs of ZipOperation.
    Description: The inputs of ZipOperation must not be empty.
    Expectation: The size of inputs of ZipOperation must be greater than 0.
    """
    class Net(nn.Cell):
        @jit
        def construct(self, x, y):
            return x, y + 1

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    m = Parameter(Tensor([1, 2, 3]), name="m")
    n = Tensor([1, 1, 1])
    ret = net(m, n)
    assert isinstance(ret, tuple)
    assert isinstance(ret[0], Parameter)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'], level_mark='level2', card_mark='onecard',
          essential_mark='unessential')
def test_graph_return_parameter_of_input_2():
    """
    Feature: Check the size of inputs of ZipOperation.
    Description: The inputs of ZipOperation must not be empty.
    Expectation: The size of inputs of ZipOperation must be greater than 0.
    """
    class Net(nn.Cell):
        @jit
        def construct(self, x, y):
            return x, y + 1

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    m = Parameter(Tensor([1, 2, 3]), name="param")
    n = Tensor([1, 1, 1])
    ret = net(m, n)
    assert isinstance(ret, tuple)
    assert isinstance(ret[0], Parameter)
