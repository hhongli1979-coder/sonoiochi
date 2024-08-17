# Copyright 2024 Huawei Technologies Co., Ltd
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
import pytest
import mindspore as ms
import mindspore.ops.operations as P
import mindspore.ops as ops
import mindspore.nn as nn

from mindspore import context, Tensor
from mindspore.common.parameter import Parameter
from tests.mark_utils import arg_mark

context.set_context(mode=context.GRAPH_MODE)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_bprop_assign_func():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    assign_add = P.AssignAdd()
    assign = P.Assign()

    class Net(nn.Cell):
        def construct(self, x, y):
            assign(x, 3)
            return x + y

        def bprop(self, x, y, out, dout):
            assign_add(x, y)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net
            self.grad_op = ops.GradOperation(get_all=True)

        def construct(self, x, y):
            out1 = self.net(x, y)
            gradient_function = self.grad_op(self.net)
            out2 = gradient_function(x, y)
            return out1, out2

    x = Parameter(Tensor(1, dtype=ms.int32), name='para')
    y = ms.Tensor(2, dtype=ms.int32)
    out = GradNet(Net())(x, y)
    assert out[0] == 5
    assert out[1] == (6, 3)
    assert x == 5


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skip(reason="unsupported")
def test_bprop_assign_func_isolated_node():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    assign_add = P.AssignAdd()
    assign = P.Assign()

    class Net(nn.Cell):
        def construct(self, x, y):
            assign(x, 3)
            return x + y

        def bprop(self, x, y, out, dout):
            assign_add(x, y)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net
            self.grad_op = ops.GradOperation(get_all=True)

        def construct(self, x, y):
            out = self.net(x, y)
            gradient_function = self.grad_op(self.net)
            gradient_function(x, y)
            return out, x

    x = Parameter(Tensor(1, dtype=ms.int32), name='para')
    y = ms.Tensor(2, dtype=ms.int32)
    out = GradNet(Net())(x, y)
    assert out[0] == 5
    assert out[1] == 5
