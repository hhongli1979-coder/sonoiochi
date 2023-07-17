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

import numpy as np

import mindspore as ms
from mindspore import context, Tensor, Parameter
from mindspore.common.api import _cell_graph_executor
from mindspore.nn import Cell, TrainOneStepCell, AdamWeightDecay
from mindspore.ops import operations as P


def setup_function():
    context.set_auto_parallel_context(dataset_strategy="full_batch")


class Net(Cell):
    def __init__(self):
        super().__init__()
        self.gather = P.Gather()
        self.parameter = Parameter(Tensor(np.ones([64, 2]), dtype=ms.float32), "w1")

    def construct(self, x, b):
        output = self.gather(self.parameter, x, 0)
        for _ in range(10):
            output = output + b
        return output


_x = Tensor(np.ones([4, 32]), dtype=ms.int32)
_b = Tensor(np.ones([1, 1, 2]), dtype=ms.float32)


def test_net(net):
    net = Net()
    optimizer = AdamWeightDecay(net.trainable_params())
    train_net = TrainOneStepCell(net, optimizer)
    train_net.set_train()
    _cell_graph_executor.compile(train_net, _x, _b)
    context.reset_auto_parallel_context()
