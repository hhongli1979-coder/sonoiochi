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
import pytest

import mindspore as ms
from mindspore import context, Tensor, Parameter
from mindspore.common.api import _executor
from mindspore.nn import Cell, TrainOneStepCell, Momentum
from mindspore.ops import operations as P

class Net(Cell):
    def __init__(self, weight, width=4, strategy1=None, strategy2=None, is_parameter=True):
        super().__init__()
        self.topk = P.TopK(sorted=True).shard(strategy1)
        self.equal = P.Equal().shard(strategy2)
        self.width = width
        self.mul = P.Mul().shard(strategy2)
        if is_parameter:
            self.weight = Parameter(weight, "w")
        else:
            self.weight = weight

    def construct(self, inputs, ids):
        x = self.mul(inputs, self.weight)
        _, index = self.topk(x, self.width)
        out = self.equal(ids, index)
        return out


class Net1(Cell):
    def __init__(self, weight, width=4, strategy1=None, strategy2=None, is_parameter=True):
        super().__init__()
        self.topk = P.TopK(sorted=True).shard(strategy1)
        self.width = width
        self.mul = P.Mul().shard(strategy2)
        if is_parameter:
            self.weight = Parameter(weight, "w")
        else:
            self.weight = weight

    def construct(self, inputs, ids):
        x = self.mul(inputs, self.weight)
        value, _ = self.topk(x, self.width)
        return value


_w1 = Tensor(np.ones([128, 64, 64]), dtype=ms.float32)
_x1 = Tensor(np.ones([128, 64, 64]), dtype=ms.float32)
_ids = Tensor(np.ones([128, 64, 4]), dtype=ms.int32)


def compile_net(net):
    context.set_context(save_graphs=True)
    optimizer = Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    train_net = TrainOneStepCell(net, optimizer)
    train_net.set_auto_parallel()
    _executor.compile(train_net, _x1, _ids)
    context.reset_auto_parallel_context()


def test_topk():
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    strategy1 = ((4, 2, 1),)
    strategy2 = ((4, 2, 1), (4, 2, 1))
    net = Net(_w1, 4, strategy1, strategy2)
    compile_net(net)


def test_topk_no_full():
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    strategy1 = ((2, 2, 1),)
    strategy2 = ((4, 2, 1), (4, 2, 1))
    net = Net(_w1, 4, strategy1, strategy2)
    compile_net(net)


def test_topk_last_dim():
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    strategy1 = ((1, 2, 4),)
    strategy2 = ((1, 2, 4), (1, 2, 4))
    net = Net(_w1, 4, strategy1, strategy2)
    with pytest.raises(RuntimeError):
        compile_net(net)


def test_topk_last_dim_no_full():
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    strategy1 = ((1, 2, 2),)
    strategy2 = ((1, 2, 4), (1, 2, 4))
    net = Net(_w1, 4, strategy1, strategy2)
    with pytest.raises(RuntimeError):
        compile_net(net)


def test_topk_output():
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    strategy1 = ((4, 2, 1),)
    strategy2 = ((4, 2, 1), (4, 2, 1))
    net = Net1(_w1, 4, strategy1, strategy2)
    compile_net(net)


def test_topk_output_last_dim():
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    strategy1 = ((1, 2, 4),)
    strategy2 = ((1, 2, 4), (1, 2, 4))
    net = Net1(_w1, 4, strategy1, strategy2)
    with pytest.raises(RuntimeError):
        compile_net(net)


def test_topk_output_no_full():
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    strategy1 = ((2, 2, 1),)
    strategy2 = ((4, 2, 1), (4, 2, 1))
    net = Net1(_w1, 4, strategy1, strategy2)
    compile_net(net)


def test_topk_no_strategy():
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    strategy1 = None
    strategy2 = ((4, 2, 1), (4, 2, 1))
    net = Net(_w1, 4, strategy1, strategy2)
    compile_net(net)


def test_topk_auto_parallel():
    context.set_auto_parallel_context(parallel_mode="auto_parallel", device_num=8, global_rank=0)
    net = Net(_w1, 4)
    compile_net(net)
