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
"""test tuple grad"""

import math
import numpy as np
import pytest
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.context as context
from mindspore import Tensor
from mindspore import dtype as mstype
context.set_context(grad_for_tuple_tensor=True)


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.sin = ops.Sin()
        self.cos = ops.Cos()

    def construct(self, tuple_input):
        x = tuple_input[0]
        y = tuple_input[1]
        return self.sin(x), self.cos(y)


class AddNNet(nn.Cell):
    def __init__(self):
        super(AddNNet, self).__init__()
        self.addn = ops.AddN()

    def construct(self, input_tuple):
        return self.addn(input_tuple)


class Grad(nn.Cell):
    def __init__(self, net):
        super(Grad, self).__init__()
        self.net = net
        self.grad_op = ops.GradOperation()

    def construct(self, x):
        gradient_function = self.grad_op(self.net)
        return gradient_function(x)


@pytest.mark.level0
@pytest.mark.env_onecard
def test_tuple_input_graph():
    context.set_context(mode=context.GRAPH_MODE)
    x = Tensor([math.pi], dtype=mstype.float32)
    y = Tensor([0], dtype=mstype.float32)
    expect_x_grad = Tensor([-1], dtype=mstype.float32)
    expect_y_grad = Tensor([0], dtype=mstype.float32)
    grad = Grad(Net())((x, y))
    assert isinstance(grad, tuple)
    assert len(grad) == 2
    assert np.allclose(grad[0].asnumpy(), expect_x_grad.asnumpy())
    assert np.allclose(grad[1].asnumpy(), expect_y_grad.asnumpy())


@pytest.mark.level0
@pytest.mark.env_onecard
def test_tuple_input_pynative():
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor([math.pi], dtype=mstype.float32)
    y = Tensor([0], dtype=mstype.float32)
    expect_x_grad = Tensor([-1], dtype=mstype.float32)
    expect_y_grad = Tensor([0], dtype=mstype.float32)
    grad = Grad(Net())((x, y))
    assert isinstance(grad, tuple)
    assert len(grad) == 2
    assert np.allclose(grad[0].asnumpy(), expect_x_grad.asnumpy())
    assert np.allclose(grad[1].asnumpy(), expect_y_grad.asnumpy())


@pytest.mark.level0
@pytest.mark.env_onecard
def test_addn_grad_graph():
    context.set_context(mode=context.GRAPH_MODE)
    x = Tensor([[1, 1], [2, 2]], dtype=mstype.float32)
    y = Tensor([[3, 3], [4, 4]], dtype=mstype.float32)
    expect_x_grad = Tensor([[1, 1], [1, 1]], dtype=mstype.float32)
    expect_y_grad = Tensor([[1, 1], [1, 1]], dtype=mstype.float32)
    grad = Grad(AddNNet())((x, y))
    assert isinstance(grad, tuple)
    assert len(grad) == 2
    assert np.allclose(grad[0].asnumpy(), expect_x_grad.asnumpy())
    assert np.allclose(grad[1].asnumpy(), expect_y_grad.asnumpy())


@pytest.mark.level0
@pytest.mark.env_onecard
def test_addn_grad_pynative():
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor([[1, 1], [2, 2]], dtype=mstype.float32)
    y = Tensor([[3, 3], [4, 4]], dtype=mstype.float32)
    expect_x_grad = Tensor([[1, 1], [1, 1]], dtype=mstype.float32)
    expect_y_grad = Tensor([[1, 1], [1, 1]], dtype=mstype.float32)
    grad = Grad(AddNNet())((x, y))
    assert isinstance(grad, tuple)
    assert len(grad) == 2
    assert np.allclose(grad[0].asnumpy(), expect_x_grad.asnumpy())
    assert np.allclose(grad[1].asnumpy(), expect_y_grad.asnumpy())
