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

"""Operator Parallel Example"""

import mindspore as ms
import mindspore.dataset as ds
from mindspore import nn, context, Parameter
from mindspore.communication import init
from mindspore.common.initializer import initializer
from mindspore.train import Model
from mindspore import ops as P
from mindspore import lazy_inline
import numpy as np

class MatMulCell(nn.Cell):
    def __init__(self, strategy1, strategy2, param=None, dtype=ms.float32):
        super().__init__()
        self.param = Parameter(initializer("zeros", [512, 512]), name="param")
        if param is not None:
            self.param = param
        self.param1 = Parameter(initializer("zeros", [512, 512]), name="param1")
        self.matmul = P.MatMul().shard(strategy1)
        self.matmul1 = P.MatMul().shard(strategy2)
        self.cast = P.Cast()
        self.dtype = dtype
    def construct(self, x):
        out = self.matmul(self.cast(x, self.dtype), self.cast(self.param, self.dtype))
        out = self.matmul1(out, self.cast(self.param1, self.dtype))
        return out

class ParamNet(nn.Cell):
    def __init__(self, strategy1, strategy2, param=None, micro_batch=4, dtype=ms.float32):
        super().__init__()
        self.micro_batch = micro_batch
        self.block = nn.CellList()
        for _ in range(self.micro_batch):
            cell = MatMulCell(strategy1, strategy2, param, dtype)
            self.block.append(cell)

    def construct(self, x):
        for i in range(self.micro_batch):
            x = self.block[i](x)
        return x

class ParamNetLazyInline(ParamNet):
    def __init__(self, strategy1, strategy2, param=None, micro_batch=4, dtype=ms.float32):
        super().__init__(strategy1=strategy1, strategy2=strategy2, param=param, micro_batch=micro_batch, dtype=dtype)
        for i in range(self.micro_batch):
            self.block[i].pipeline_stage = i // 2

class WithLossCell(nn.Cell):
    @lazy_inline
    def __init__(self, backbone, loss_fn):
        super(WithLossCell, self).__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn
        self._get_attr_from_cell(backbone)

    def construct(self, data, label):
        out = self._backbone(data)
        return self._loss_fn(out, label)

def generator1():
    for _ in range(10):
        yield np.ones((512, 512), dtype=np.float32), np.ones((512, 512), dtype=np.float32)

def test_matmul_net():
    '''
    Feature: lazy_inline
    Description: matmul net
    Expectation: success
    '''
    ms.set_context(mode=ms.GRAPH_MODE)
    ms.set_context(max_device_memory="28GB")
    init()
    ms.set_seed(1)
    context.reset_auto_parallel_context()
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", pipeline_stages=2,
                                      enable_parallel_optimizer=True, device_num=8)
    dataset = ds.GeneratorDataset(source=generator1, column_names=["data", "label"])
    net = ParamNetLazyInline(strategy1=((4, 1), (1, 1)), strategy2=((2, 1), (1, 1)),
                             param=Parameter(initializer("ones", [512, 512]), name="param1"))
    loss_net = nn.PipelineCell(WithLossCell(net, nn.SoftmaxCrossEntropyWithLogits(reduction="mean")), 4)
    optim = nn.Momentum(learning_rate=0.01, momentum=0.9, params=net.get_parameters())
    model = Model(loss_net, optimizer=optim)
    model.train(1, dataset)
