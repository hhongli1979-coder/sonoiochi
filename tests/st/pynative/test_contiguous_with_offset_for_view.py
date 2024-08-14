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
# ==============================================================================
import pytest
import torch
import numpy as np
import mindspore
import mindspore as ms
import mindspore.nn as nn
from mindspore import grad
from mindspore.nn import Cell
from mindspore.common.parameter import Parameter
from mindspore import Tensor, ops
from tests.mark_utils import arg_mark
from mindspore.ops import operations as P
from mindspore import context
from mindspore.ops.operations import math_ops as MP


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_view_contiguous_before_acl():
    """
    Feature: view -> acl.
    Description: contiguous tensor with offset to acl and inplace adam.
    Expectation: No exception.
    """

    class ParamNet(Cell):
        def __init__(self, var, m, v):
            super(ParamNet, self).__init__()
            self.var = var
            self.m = m
            self.v = v
            self.adam = ops.Adam()

        def construct(self, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad):
            out = self.adam(self.var, self.m, self.v, beta1_power, beta2_power, lr, beta1, beta2,
                            epsilon, grad)
            return out

    context.set_context(mode=context.PYNATIVE_MODE)
    origin_tensor = Tensor(np.ones([3, 2, 2]).astype(np.float32))
    gradient = Tensor(np.ones([2, 2]).astype(np.float32))
    var = Parameter(origin_tensor[0], name="var")
    m = Parameter(origin_tensor[1], name="m")
    v = Parameter(origin_tensor[2], name="v")
    net = ParamNet(var, m, v)
    output = net(0.9, 0.999, 0.001, 0.9, 0.999, 1e-8, gradient)
    assert np.allclose(origin_tensor[0].asnumpy(), output[0].asnumpy())


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_view_contiguous_before_aclnn():
    """
    Feature: view -> aclnn.
    Description: contiguous tensor with offset to aclnn.
    Expectation: No exception.
    """

    class Net(Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.sqrt = ops.Sqrt()

        def construct(self, x):
            return self.sqrt(x)

    context.set_context(mode=context.PYNATIVE_MODE)
    origin_tensor = Tensor(np.ones([3, 2, 2]).astype(np.float32))
    origin_tensor += 1
    net = Net()
    output = net(origin_tensor[0])
    expect_tensor = Tensor(np.ones([2, 2]).astype(np.float32))
    expect_tensor += 1
    expect_output = net(expect_tensor)
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())


class NetTest(Cell):
    def __init__(self):
        super().__init__()
        self.sinc = MP.Sinc()
        self.reduce_sum = P.ReduceMax(keep_dims=False)
        self.relu = P.ReLU()

    def construct(self, x, indices):
        unique_indices = self.relu(indices)
        x = self.reduce_sum(x, unique_indices)
        return self.sinc(x)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_view_contiguous_before_graph():
    """
    Feature: view -> graph.
    Description: contiguous tensor with offset to graph.
    Expectation: No exception.
    """
    context.set_context(jit_level='O0')
    data_x = np.random.randn(2, 7, 3, 8, 8, 8).astype(np.float32)
    x = Tensor(data_x) + 100
    data_indices = np.unique(np.random.randint(2, 4, size=4).astype(np.int32))
    indices = Tensor(data_indices)
    real_input_x = x[0]
    context.set_context(mode=mindspore.GRAPH_MODE, device_target="Ascend")
    out_ms = NetTest()(real_input_x, indices)

    y = torch.tensor(data_x) + 100
    real_input_y = y[0]
    indices_pt = torch.tensor(data_indices)
    unique_indices = list(torch.relu(indices_pt).numpy())
    y_reduce = torch.amax(input=real_input_y, dim=unique_indices, keepdims=False)
    out_tf = torch.sinc(y_reduce)
    assert np.allclose(out_ms.asnumpy(), out_tf, 0.0001, 0.0001)


# Cell object to be differentiated
class MulNet(nn.Cell):
    def construct(self, x, y, z):
        return x * y * z


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_view_contiguous_before_grad():
    """
    Feature: view -> grad.
    Description: contiguous tensor with offset to grad.
    Expectation: No exception.
    """
    try:
        context.set_context(pynative_synchronize=True)

        x = Tensor([0, 1, 2], ms.float32)[1:]
        y = Tensor([-2, 3, 4], ms.float32)[:2]
        z = Tensor([[0, 0], [0, 3]], ms.float32)[1]
        net1 = MulNet()
        net1.set_inputs(Tensor(shape=[None], dtype=ms.float32), y, z)
        output = grad(net1, grad_position=(1, 2))(x, y, z)
        assert (output[0].asnumpy() == np.array([0, 6], dtype=np.float32)).all()
        assert (output[1].asnumpy() == np.array([-2, 6], dtype=np.float32)).all()

        net2 = MulNet()
        output = grad(net2, grad_position=(1, 2))(x, y, z)
        assert (output[0].asnumpy() == np.array([0, 6], dtype=np.float32)).all()
        assert (output[1].asnumpy() == np.array([-2, 6], dtype=np.float32)).all()
    finally:
        context.set_context(pynative_synchronize=False)
