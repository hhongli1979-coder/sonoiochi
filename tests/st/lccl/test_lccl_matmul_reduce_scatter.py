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

"""test lccl matmul_reduce_scatter with 8p"""

import os
import numpy as np

import mindspore.common.dtype as mstype
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter
from mindspore.communication.management import init, HCCL_WORLD_COMM_GROUP, get_rank, get_group_size
from mindspore import context, Tensor


init()
rank = get_rank()
size = get_group_size()
row_data = 4096/size
x = Tensor(np.random.rand(4096, 4096).astype(np.float16)*0.01)
weight1 = np.random.rand(4096, 4096).astype(np.float16)*0.01
weight2 = np.random.rand(4096, row_data).astype(np.float16)*0.01
weight3 = np.random.rand(4096, row_data).astype(np.float16)*0.01


class MatmulReduceScatterNet(nn.Cell):
    def __init__(self):
        super(MatmulReduceScatterNet, self).__init__()
        self.weight1 = Parameter(initializer(
            Tensor(weight1), weight1.shape), name='weight1')
        self.weight2 = Parameter(initializer(
            Tensor(weight2), weight2.shape), name='weight2')
        self.weight3 = Parameter(initializer(
            Tensor(weight3), weight3.shape), name='weight3')

        self.matmul1 = P.MatMul()
        self.matmul2 = P.MatMul()
        self.matmul3 = P.MatMul()

        self.reduce_scatter1 = P.ReduceScatter(P.ReduceOp.SUM, group=HCCL_WORLD_COMM_GROUP)
        self.reduce_scatter2 = P.ReduceScatter(P.ReduceOp.MAX, group=HCCL_WORLD_COMM_GROUP)
        self.reduce_scatter3 = P.ReduceScatter(P.ReduceOp.MIN, group=HCCL_WORLD_COMM_GROUP)

    def construct(self, input_x):
        output = self.matmul1(input_x, self.weight1)
        output = self.reduce_scatter1(output)
        output = output * 0.01
        output = self.matmul2(output, self.weight2)
        output = self.reduce_scatter2(output)
        output = output * 0.03
        output = self.matmul3(output, self.weight3)
        output = self.reduce_scatter3(output)
        return output


def test_MatmulReduceScatter():
    '''
    Feature: lccl MatmulReduceScatter fustion operator test.
    Description: lccl MatmulReduceScatter 8P case.
    Expectation: success
    '''
    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
    context.set_context(jit_level='O0')
    init()
    '''
    os.environ['MS_ENABLE_LCCL'] = "off" #关闭lccl纯通信
    os.environ['LCCL_ENABLE_FUSION'] = "off" #关闭lccl通算

    net = AllGatherMatmulNet(seq_len, hidden_size, dp, mp)
    expect_out1 = net(x)[0].asnumpy()
    expect_out = net(x)[1].asnumpy()

    os.environ['MS_ENABLE_LCCL'] = "on" #使能lccl纯通信
    os.environ['LCCL_ENABLE_FUSION'] = "on" #使能lccl通算

    mte_net = AllGatherMatmulNet(seq_len, hidden_size, dp, mp)
    mte_out1 = mte_net(x)[0].asnumpy()
    mte_out = mte_net(x)[1].asnumpy()

    assert np.allclose(expect_out1, mte_out1, 1e-2, 1e-2)
    assert np.allclose(expect_out, mte_out, 1e-2, 1e-2)
    '''
    mte_net = MatmulReduceScatterNet()
    mte_out = mte_net(x).asnumpy()
    print(f"====result: {mte_out}")

