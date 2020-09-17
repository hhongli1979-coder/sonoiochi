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
import numpy as np
import mindspore as ms
import mindspore.context as context
import mindspore.common.dtype as mstype
from mindspore import Tensor, Parameter
import mindspore.nn as nn
from mindspore.common.api import _executor
from mindspore.nn import Cell, TrainOneStepCell, Momentum
from mindspore.ops import operations as P


class Net(nn.Cell):
    def __init__(self, mul_weight1, mul_weight2, mul_weight3, axis=0):
        super(Net, self).__init__()
        self.mul1 = P.Mul().shard(((1, 4), (1, 4)))
        self.mul2 = P.Mul().shard(((1, 4), (1, 4)))
        self.mul3 = P.Mul().shard(((1, 4), (1, 4)))
        self.pack = P.Pack(axis=axis).shard(((1, 4), (1, 4), (1, 4)))
        self.weight1 = Parameter(mul_weight1, "w1")
        self.weight2 = Parameter(mul_weight2, "w2")
        self.weight3 = Parameter(mul_weight3, "w3")

    def construct(self, x):
        out1 = self.mul1(x, self.weight1)
        out2 = self.mul2(x, self.weight2)
        out3 = self.mul3(x, self.weight3)
        out = self.pack((out1, out2, out3))
        return out


_w1 = Tensor(np.random.uniform(size=[8, 8]), dtype=ms.float32)
_w2 = Tensor(np.random.uniform(size=[8, 8]), dtype=ms.float32)
_w3 = Tensor(np.random.uniform(size=[8, 8]), dtype=ms.float32)
_x = Tensor(np.ones([8, 8]), dtype=ms.float32)

def compile_net(net):
    optimizer = Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    train_net = TrainOneStepCell(net, optimizer)
    train_net.set_auto_parallel()
    _executor.compile(train_net, _x)
    context.reset_auto_parallel_context()

def test_split():
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=4, global_rank=0)
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
    net = Net(_w1, _w2, _w3, 0)
    compile_net(net)
