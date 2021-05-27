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

import numpy as np
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, context
from mindspore.common.parameter import Parameter
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits
from mindspore.nn.optim.momentum import Momentum
from mindspore.ops import operations as P
from mindspore.train import Model
from mindspore.context import ParallelMode
from .test_transpose import Dataset

class TransposeNet(nn.Cell):
    def __init__(self, strategy1, strategy2, strategy3, w_shape):
        super(TransposeNet, self).__init__()
        self.matmul = P.MatMul().shard(strategy1)
        self.matmul_weight = Parameter(Tensor(np.ones(w_shape), dtype=ms.float32), name="weight")
        self.transpose1 = P.Transpose().shard(strategy2)
        self.transpose2 = P.Transpose().shard(strategy3)
        self.reshape = P.Reshape()
        self.relu = P.ReLU()

    def construct(self, x):
        x = self.matmul(x, self.matmul_weight)
        x = self.transpose1(x, (1, 0))
        x = self.transpose2(x, (1, 0))
        x = self.reshape(x, (-1, 8))
        x = self.relu(x)
        return x


def transpose_net(strategy1, strategy2, strategy3, w_shape):
    context.set_context(device_target="Ascend")
    return TransposeNet(strategy1, strategy2, strategy3, w_shape)


def transpose_common(strategy1, strategy2, strategy3,
                     data_dim, weight_dim1, weight_dim2, device_num, parallel_mode):
    learning_rate = 0.1
    momentum = 0.9
    epoch_size = 2

    context.reset_auto_parallel_context()
    context.set_auto_parallel_context(parallel_mode=parallel_mode, device_num=device_num,
                                      parameter_broadcast=False)
    predict = Tensor(np.ones([data_dim, weight_dim1]), dtype=ms.float32)
    label = Tensor(np.ones([data_dim * weight_dim2 // 8]), dtype=ms.int32)
    dataset = Dataset(predict, label, 2)
    w_shape = [weight_dim1, weight_dim2]
    net = transpose_net(strategy1, strategy2, strategy3, w_shape)
    loss = SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    opt = Momentum(net.trainable_params(), learning_rate, momentum)
    context.set_context(mode=context.GRAPH_MODE)
    model = Model(net, loss, opt)
    model.train(epoch_size, dataset, dataset_sink_mode=False)


def test_transpose1():
    strategy1 = ((24, 8), (8, 1)) # shape: [data_dim, weight_dim1],[weight_dim1, weight_dim2]
    strategy2 = ((24, 8),) # shape: [data_dim, weight_dim2]
    strategy3 = ((8, 24),) # shape: [weight_dim2, data_dim]
    data_dim = 32
    weight_dim1 = 128
    weight_dim2 = 256
    device_num = 24 * 8
    transpose_common(strategy1, strategy2, strategy3,
                     data_dim, weight_dim1, weight_dim2, device_num, ParallelMode.SEMI_AUTO_PARALLEL)

def test_transpose1_auto():
    strategy1 = ((24, 8), (8, 1)) # shape: [data_dim, weight_dim1],[weight_dim1, weight_dim2]
    strategy2 = ((24, 8),) # shape: [data_dim, weight_dim2]
    strategy3 = ((8, 24),) # shape: [weight_dim2, data_dim]
    data_dim = 32
    weight_dim1 = 128
    weight_dim2 = 256
    device_num = 24 * 8
    transpose_common(strategy1, strategy2, strategy3,
                     data_dim, weight_dim1, weight_dim2, device_num, ParallelMode.AUTO_PARALLEL)

def test_transpose2():
    strategy1 = ((24 * 4, 1), (1, 1)) # shape: [data_dim, weight_dim1],[weight_dim1, weight_dim2]
    strategy2 = ((3 * 4, 1),) # shape: [data_dim, weight_dim2]
    strategy3 = ((1, 3 * 4),) # shape: [weight_dim2, data_dim]
    data_dim = 32
    weight_dim1 = 128
    weight_dim2 = 256
    device_num = 24 * 4
    transpose_common(strategy1, strategy2, strategy3,
                     data_dim, weight_dim1, weight_dim2, device_num, ParallelMode.SEMI_AUTO_PARALLEL)

def test_transpose3():
    strategy1 = ((8, 1), (1, 3 * 8)) # shape: [data_dim, weight_dim1],[weight_dim1, weight_dim2]
    strategy2 = ((8, 3 * 8),) # shape: [data_dim, weight_dim2]
    strategy3 = ((3 * 8, 8),) # shape: [weight_dim2, data_dim]
    data_dim = 32
    weight_dim1 = 128
    weight_dim2 = 256 * 3
    device_num = 24 * 8
    transpose_common(strategy1, strategy2, strategy3,
                     data_dim, weight_dim1, weight_dim2, device_num, ParallelMode.SEMI_AUTO_PARALLEL)

def test_transpose3_auto():
    strategy1 = ((8, 1), (1, 3 * 8)) # shape: [data_dim, weight_dim1],[weight_dim1, weight_dim2]
    strategy2 = ((8, 3 * 8),) # shape: [data_dim, weight_dim2]
    strategy3 = ((3 * 8, 8),) # shape: [weight_dim2, data_dim]
    data_dim = 32
    weight_dim1 = 128
    weight_dim2 = 256 * 3
    device_num = 24 * 8
    transpose_common(strategy1, strategy2, strategy3,
                     data_dim, weight_dim1, weight_dim2, device_num, ParallelMode.SEMI_AUTO_PARALLEL)

def test_transpose4():
    strategy1 = ((1, 1), (1, 24 * 8)) # shape: [data_dim, weight_dim1],[weight_dim1, weight_dim2]
    strategy2 = ((1, 3 * 8),) # shape: [data_dim, weight_dim2]
    strategy3 = ((3 * 8, 1),) # shape: [weight_dim2, data_dim]
    data_dim = 32
    weight_dim1 = 128
    weight_dim2 = 256 * 3
    device_num = 24 * 8
    transpose_common(strategy1, strategy2, strategy3,
                     data_dim, weight_dim1, weight_dim2, device_num, ParallelMode.SEMI_AUTO_PARALLEL)
