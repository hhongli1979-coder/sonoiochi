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
""" test tuple input """
from mindspore import nn, ops, context
import mindspore as ms

context.set_context(mode=context.GRAPH_MODE)


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()

    def construct(self, x_tuple):
        return ops.add(x_tuple[0], x_tuple[1])


def test_parameter_in_tuple():
    """
    Feature: tuple as cell input.
    Description: tuple(Parameter) test.
    Expectation: No exception.
    """
    # parameter in tuple.
    net = Net()
    x1 = ms.Parameter(ms.Tensor([1, 2]), "x1")
    x2 = ms.Tensor([3, 4])
    net((x1, x2))


def test_parameter_in_mutable_tuple():
    """
    Feature: tuple as cell input.
    Description: mutable(tuple(Parameter)) test.
    Expectation: No exception.
    """
    net = Net()
    x1 = ms.Parameter(ms.Tensor([1, 2]), "x1")
    x2 = ms.Tensor([3, 4])
    net(ms.mutable((x1, x2)))


def test_mutable_tensor_in_tuple():
    """
    Feature: tuple as cell input.
    Description: tuple(mutable(Tensor)) test.
    Expectation: No exception.
    """
    net = Net()
    x1 = ms.mutable(ms.Tensor([1, 2]))
    x2 = ms.Tensor([3, 4])
    net((x1, x2))


def test_tensor_in_mutable_tuple():
    """
    Feature: tuple as cell input.
    Description: mutable(tuple(Tensor)) test.
    Expectation: No exception.
    """
    net = Net()
    x1 = ms.Tensor([1, 2])
    x2 = ms.Tensor([3, 4])
    net(ms.mutable((x1, x2)))


def test_mutable_tensor_in_mutable_tuple():
    """
    Feature: tuple as cell input.
    Description: mutable(tuple(mutable(Tensor))) test.
    Expectation: No exception.
    """
    net = Net()
    x1 = ms.mutable(ms.Tensor([1, 2]))
    x2 = ms.Tensor([3, 4])
    net(ms.mutable((x1, x2)))
