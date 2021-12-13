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
""" TOY """

import os
import numpy as np

import mindspore.nn as nn

from mindspore import context, Parameter
from mindspore import Tensor

from mindspore.ops import composite
from mindspore.ops import operations as P
from mindspore.common import dtype as mstype
from mindspore.train import Model
from mindspore.nn import WithLossCell, TrainOneStepCell

import mindspore.nn.probability.zhusuan as zs

class ReduceMeanLoss(nn.L1Loss):
    def construct(self, base, target):
        return (target - base)**2


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.w1 = Parameter(Tensor(np.array([1.0], np.float32)), name='w1')
        self.w2 = Parameter(Tensor(np.array([1.0], np.float32)), name='w2')
    def construct(self, x):
        return x * self.w1 + self.w2


def main():
    # We currently support GRAPH mode with device GPU
    # context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    context.set_context(mode=context.PYNATIVE_MODE, device_target='CPU')

    epoch_size = 3000

    network = Net()
    # define loss
    # learning rate setting
    lr = 0.01
    net_loss = ReduceMeanLoss()
    net_opt = zs.SGLD(network.trainable_params(), lr)
    net_with_loss = WithLossCell(network, net_loss)
    net = TrainOneStepCell(net_with_loss, net_opt)
    net.set_train()

    print("============== Starting Training ==============")
    for step in range(epoch_size):
        #output = net(inputs[0],inputs[1])
        output = net( Tensor(np.array([[3]], np.float32)), Tensor(np.array([[6]], np.float32)))
        print("epoch: {0}/{1}, losses: {2}".format(step + 1, epoch_size, output.asnumpy(), flush=True))

if __name__ == '__main__':
    main()
