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
# ============================================================================
""" test adam """
import numpy as np

import mindspore.nn as nn
from mindspore import Tensor
from mindspore.nn import TrainOneStepWithLossScaleCell, DynamicLossScaleUpdateCell
from mindspore.nn.optim import Momentum
from mindspore import context
from parallel.utils.utils import compile_net


def setup_function():
    context.set_auto_parallel_context(dataset_strategy="full_batch")


class Net(nn.Cell):
    """Net definition"""

    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Dense(768, 768, activation='relu')
        self.fc2 = nn.Dense(768, 768, activation='relu')

    def construct(self, x):
        q = self.fc1(x)
        k = self.fc2(q)
        return k


class FullNet(nn.Cell):
    """Net definition"""

    def __init__(self):
        super(FullNet, self).__init__()
        self.net1 = Net()
        self.net2 = Net()
        self.layer_norm = nn.LayerNorm(normalized_shape=(768,))

        self.net1.pipeline_stage = 0
        self.layer_norm.pipeline_stage = 0
        self.net2.pipeline_stage = 1

    def construct(self, x, y):
        out = self.net1(x)
        out = self.layer_norm(out)
        y = self.net2(out)
        return y


def test_two_net_with_different_stages():
    """
    Feature: test mirror insert when there is a subgraph
    Description: test mirror insert
    Expectation: compile success
    """
    context.set_context(mode=context.GRAPH_MODE)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel",
                                      device_num=8, enable_parallel_optimizer=True)
    inputs = Tensor(np.ones([32, 768]).astype(np.float32))
    label = Tensor(np.zeros([32, 768]).astype(np.float32))
    net = FullNet()
    optimizer = Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    update_cell = DynamicLossScaleUpdateCell(2, 2, 2)
    train_network = TrainOneStepWithLossScaleCell(net, optimizer, update_cell)
    train_network.set_train()
    compile_net(net, inputs, label)
