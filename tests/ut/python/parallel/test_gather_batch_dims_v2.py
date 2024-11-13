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
# ============================================================================
import numpy as np
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import context
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from tests.ut.python.ops.test_math_ops import VirtualLoss
from parallel.utils.utils import ParallelValidator, compile_net
import os


def setup_function():
    context.set_auto_parallel_context(dataset_strategy="full_batch")


grad_all = C.GradOperation(get_all=True)


class NetWithLoss(nn.Cell):
    def __init__(self, network):
        super(NetWithLoss, self).__init__()
        self.loss = VirtualLoss()
        self.network = network

    def construct(self, x, y):
        predict = self.network(x, y)
        return self.loss(predict)


class GradWrap(nn.Cell):
    def __init__(self, network):
        super(GradWrap, self).__init__()
        self.network = network

    def construct(self, x, y):
        return grad_all(self.network)(x, y)


class Net(nn.Cell):
    def __init__(self, shape, axis=0, strategy1=None, strategy2=None, batch_dims=0):
        super().__init__()
        self.gatherv2 = P.Gather(batch_dims=batch_dims).shard(strategy1)
        self.mul = P.Mul().shard(strategy2)
        self.relu1 = P.ReLU()
        self.relu2 = P.ReLU().shard(strategy1)
        if strategy2:
            self.relu1.shard(strategy2)
        self.index = None
        if shape:
            self.index = Tensor(np.ones(shape), dtype=ms.int32)
        else:
            self.index = Tensor(1, dtype=ms.int32)
        self.axis = axis

    def construct(self, x, y):
        out = self.relu1(x)
        out = out - x
        out = self.relu2(out)
        out = out - y
        return out


def compile_graph(net, device_num, parallel_mode, x, y):
    context.set_auto_parallel_context(
        parallel_mode="auto_parallel",
        device_num=8,
        global_rank=0,
        search_mode="sharding_propagation",
    )
    os.environ["MS_DEV_DUMP_PARALLEL_DETAIL_IR"] = "1"
    net.set_train()
    phase = compile_net(net, x, y)
    os.environ["MS_DEV_DUMP_PARALLEL_DETAIL_IR"] = ""
    validator = ParallelValidator(net, phase)
    assert validator.check_node_attrs(
        "ReLU-0",
        {
            "inputs_tensor_map": "((1, 0))",
            "device_map": "(8, 1)",
            "outputs_tensor_map": "((1, 0))",
        },
        0,
    )
    assert validator.check_node_attrs(
        "Sub-0",
        {
            "inputs_tensor_map": "((1, 0), (1, 0))",
            "device_map": "(2, 4)",
            "outputs_tensor_map": "((1, 0))",
        },
        0,
    )
    assert validator.check_node_attrs(
        "Sub-1",
        {
            "inputs_tensor_map": "((1, 0), (0))",
            "device_map": "(2, 4)",
            "outputs_tensor_map": "((1, 0))",
        },
        0,
    )
    assert validator.check_node_attrs(
        "ReLU-1",
        {
            "inputs_tensor_map": "((1, 0))",
            "device_map": "(2, 4)",
            "outputs_tensor_map": "((1, 0))",
        },
        0,
    )


def test_gather_2x0():
    """
    Feature: distribute operator gather
    Description: gather net with strategy in semi auto parallel, gather axis is 0.
    Expectation: compile done without error.
    """
    context.set_context(save_graphs=True, save_graphs_path="./graphs")
    strategy1 = ((2, 4),)
    strategy2 = ((8, 1),)
    net = GradWrap(
        NetWithLoss(Net(shape=(), axis=0, strategy1=strategy1, strategy2=strategy2))
    )
    x = Tensor(np.ones([32, 64]), dtype=ms.float32)
    y = Tensor(np.ones([64]), dtype=ms.float32)
    compile_graph(net, 8, "semi_auto_parallel", x, y)
