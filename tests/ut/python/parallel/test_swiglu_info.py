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
import numpy as np
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import context
from mindspore.common.api import _cell_graph_executor
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from tests.ut.python.ops.test_math_ops import VirtualLoss


def setup_function():
    context.set_auto_parallel_context(dataset_strategy="full_batch")


grad_all = C.GradOperation(get_all=True)


# Gather Related
class NetWithLoss(nn.Cell):
    def __init__(self, network):
        super(NetWithLoss, self).__init__()
        self.loss = VirtualLoss()
        self.network = network

    def construct(self, x, y):
        predict = self.network(x, y)
        return self.loss(predict)


# Gather Related
class GradWrap(nn.Cell):
    def __init__(self, network):
        super(GradWrap, self).__init__()
        self.network = network

    def construct(self, x, y):
        return grad_all(self.network)(x, y)


# Gather Related
class Net(nn.Cell):
    def __init__(self, axis=0, strategy1=None, strategy2=None, strategy3=None,
                 shape=None, target="", gather_out_strategy=None):
        super().__init__()
        if shape is None:
            shape = [64, 64]
        self.gatherv2 = P.Gather().shard(
            strategy1, gather_out_strategy).set_device(target)
        self.mul = P.Mul().shard(strategy2)
        self.swigluInfo = P.SwigluInfo().shard(strategy3)
        self.index = Tensor(np.ones(shape), dtype=ms.int32)
        self.axis = axis

    def construct(self, x, y):
        out = self.gatherv2(x, self.index, self.axis)
        out = self.mul(out, y)
        out = self.swigluInfo(out)
        return out


def compile_graph(net, device_num, parallel_mode, x, y, search_mode="dynamic_programming"):
    context.set_auto_parallel_context(
        device_num=device_num, global_rank=0, parallel_mode=parallel_mode,
        search_mode=search_mode)
    net.set_train()
    _cell_graph_executor.compile(net, x, y)


def test_gather_and_swiglu_1():
    """
    Feature: distribute operator gather in auto parallel.
    Description: gather and swigluInfo net with strategy in semi auto parallel, gather axis is 0.
    Expectation: compile done without error.
    """
    context.set_context(save_graphs=True, save_graphs_path='./graphs')

    strategy1 = ((1, 8), (1, 1))
    strategy2 = ((4, 2, 1), (4, 2, 1))
    strategy3 = ((8, 1, 1),)
    net = GradWrap(NetWithLoss(Net(0, strategy1, strategy2, strategy3)))
    x = Tensor(np.ones([64, 64]), dtype=ms.float32)
    y = Tensor(np.ones([64, 64, 64]), dtype=ms.float32)
    compile_graph(net, 8, "semi_auto_parallel", x, y)