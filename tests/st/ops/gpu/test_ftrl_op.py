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
# ============================================================================

import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor, Parameter
from mindspore.nn import Dense
from mindspore.nn import TrainOneStepCell, WithLossCell
from mindspore.nn.optim import FTRL
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype

context.set_context(mode=context.GRAPH_MODE, device_target="GPU")


class NetFtrl(nn.Cell):
    def __init__(self):
        super(NetFtrl, self).__init__()
        self.batch_size = 1
        self.reshape = P.Reshape()
        weight = Tensor(np.ones([10, 16]).astype(np.float32) * 0.01)
        self.fc1 = Dense(16, 10, weight_init=weight)

    def construct(self, input_x):
        output = self.reshape(input_x, (self.batch_size, -1))
        output = self.fc1(output)
        return output


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_ftrl():
    epoch = 3
    net = NetFtrl()
    optimizer = FTRL(filter(lambda x: x.requires_grad,
                            net.get_parameters()), learning_rate=0.01)
    criterion = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    net_with_criterion = WithLossCell(net, criterion)
    train_network = TrainOneStepCell(
        net_with_criterion, optimizer)
    train_network.set_train()

    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    losses1 = []
    for _ in range(epoch):
        data = Tensor(np.arange(0, 16).reshape(
            1, 1, 4, 4).astype(np.float32) * 0.01)
        label = Tensor(np.array([0]).astype(np.int32))
        loss = train_network(data, label)
        losses1.append(loss.asnumpy())
    assert losses1[0] > losses1[1]
    assert losses1[1] > losses1[2]

    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    losses2 = []
    for _ in range(epoch):
        data = Tensor(np.arange(0, 16).reshape(
            1, 1, 4, 4).astype(np.float32) * 0.01)
        label = Tensor(np.array([0]).astype(np.int32))
        loss = train_network(data, label)
        losses2.append(loss.asnumpy())


class FtrlDynamic(nn.Cell):
    def __init__(self, data_type):
        super(FtrlDynamic, self).__init__()
        self.apply_ftrl = P.ApplyFtrl()
        self.var_np = np.array([[0.6, 0.4], [0.1, 0.5]]).astype(data_type)
        self.var = Parameter(Tensor(self.var_np), name="var")
        self.accum_np = np.array([[0.6, 0.5], [0.2, 0.6]]).astype(data_type)
        self.accum = Parameter(Tensor(self.accum_np), name="accum")
        self.linear_np = np.array([[0.9, 0.1], [0.7, 0.8]]).astype(data_type)
        self.linear = Parameter(Tensor(self.linear_np), name="linear")

    def construct(self, grad, lr, l1, l2, lr_power):
        return self.apply_ftrl(self.var, self.accum, self.linear, grad, lr, l1, l2, lr_power)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_ftrl_gpu_dynamic_shape():
    """
    Feature: test ftrl op in gpu
    Description: test the ops in dynamic_shape
    Expectation: expect correct shape result
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    data_type = np.float32
    net = FtrlDynamic(data_type)
    lr = 0.001
    l1 = 0.0
    l2 = 0.0
    lr_power = -0.5
    grad_dyn = Tensor(shape=[2, None], dtype=mstype.float32)
    net.set_inputs(grad_dyn, lr, l1, l2, lr_power)
    grad_np = np.random.rand(2, 2).astype(data_type)
    grad = Tensor(grad_np)
    output = net(grad, lr, l1, l2, lr_power)
    except_shape = (2, 2)
    assert output.asnumpy().shape == except_shape
