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

import numpy as np

import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.nn import TrainOneStepCell, WithLossCell
from mindspore import ops
from mindspore import Parameter
from mindspore.common.initializer import initializer
from tests.mark_utils import arg_mark

context.set_context(mode=context.GRAPH_MODE,
                    memory_optimize_level='O0')


class TestNetWithMoveTo(nn.Cell):
    """Test network"""
    def __init__(self):
        super(TestNetWithMoveTo, self).__init__()
        self.reduce_sum = ops.ReduceSum(keep_dims=False)
        self.move_to = ops.gen_ops_prim.MoveTo()

    def construct(self, x, l, r):
        axis = ops.add(l, r)
        axis = self.move_to(axis, "CPU", True)
        return self.reduce_sum(x, axis)


class TestNet(nn.Cell):
    """Test network"""
    def __init__(self):
        super(TestNet, self).__init__()
        self.reduce_sum = ops.ReduceSum(keep_dims=False)

    def construct(self, x, axis):
        return self.reduce_sum(x, axis)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_param_offload():
    '''
    Feature: Mem offload
    Description: Test memory offload for specific parameter
    Expectation: Train TestNet success
    '''
    ms.set_seed(1)
    context.set_context(jit_level='O0')
    context.set_context(memory_offload='ON')

    net = TestNet()
    net_with_move_to = TestNetWithMoveTo()

    data = Tensor(np.random.randn(64, 32, 28).astype(np.float32))
    axis = Tensor(np.ones([1]))
    zero = Tensor(np.zeros([1]))

    ret = net(data, 1)
    ret_with_move_to = net_with_move_to(data, axis, zero)

    np_ret = ret.asnumpy()
    np_with_move_to = ret_with_move_to.asnumpy()
    assert np.all(np.equal(np_ret, np_with_move_to))