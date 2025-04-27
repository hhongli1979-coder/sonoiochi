# Copyright 2025 Huawei Technologies Co., Ltd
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

import mindspore
from mindspore import Tensor, ops

import numpy as np
import mindspore as ms
from mindspore import Tensor, context
from mindspore.nn import Cell
from mindspore.parallel.shard import Layout
from mindspore.common.api import _cell_graph_executor


def setup_function():
    context.set_context(mode=ms.GRAPH_MODE)
    context.set_auto_parallel_context(dataset_strategy="full_batch")


class NetSoftmaxCrossEntropyWithLogits(Cell):
    """ SoftmaxCrossEntropyWithLogits."""

    def __init__(self, in_strategy=None, out_strategy=None):
        super(NetSoftmaxCrossEntropyWithLogits, self).__init__()
        self.SoftmaxCrossEntropyWithLogitsInfo = mindspore.ops.operations.nn_ops.SoftmaxCrossEntropyWithLogits().shard(
            in_strategy, out_strategy)

    def construct(self, logits, labels):
        res = self.SoftmaxCrossEntropyWithLogitsInfo(logits, labels)
        return res


def compile_graph(net: Cell, *inputs):
    net.set_train()
    phase, _ = _cell_graph_executor.compile(net, *inputs)
    context.reset_auto_parallel_context()
    return phase


def test_softmax_cross_entropy_semi_auto_parallel():
    """
    Features: test SoftmaxCrossEntropyWithLogits semi_auto parallel
    Description: shard with in_strategy
    Expectation: compile success
    """
    case_name = "test_softmax_cross_entropy_semi_auto_parallel"
    ir_graph_path = f"./test_cross_entropy/{case_name}"
    context.set_context(save_graphs=True, save_graphs_path=ir_graph_path)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)

    strategy1 = ((2, 1), (2, 1))
    net = NetSoftmaxCrossEntropyWithLogits(in_strategy=strategy1)
    logits = Tensor([[2, 4, 1, 4, 5], [2, 1, 2, 4, 3]], mindspore.float32)
    labels = Tensor([[0, 0, 0, 0, 1], [0, 0, 0, 1, 0]], mindspore.float32)
    compile_graph(net, logits, labels)


def test_softmax_cross_entropy():
    logits = Tensor([[2, 4, 1, 4, 5], [2, 1, 2, 4, 3]], mindspore.float32)
    labels = Tensor([[0, 0, 0, 0, 1], [0, 0, 0, 1, 0]], mindspore.float32)
    softmax_cross = ops.SoftmaxCrossEntropyWithLogits()
    loss, dlogits = softmax_cross(logits, labels)
    print(loss)
    print(dlogits)
