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
import pytest
from tests.mark_utils import arg_mark
from mindspore import Tensor, nn, ops, context, Parameter


class DependNet(nn.Cell):
    def __init__(self, value):
        super(DependNet, self).__init__()
        self.mm = ops.MatMul(transpose_a=True)
        self.var = Parameter(value, name="var")
        self.assign_add = ops.AssignAdd()
        self.depend = ops.Depend()

    def construct(self, x, y):
        z = self.mm(x, y)
        g = self.assign_add(self.var, z)
        o1 = self.depend(x + 2, z)
        o2 = self.depend(y + 3, g)
        return o1, o2


def get_output(net, x, y, z, enable_graph_kernel=False):
    if enable_graph_kernel:
        context.set_context(jit_config={"jit_level": "O1"})
        context.set_context(graph_kernel_flags="--enable_cluster_ops=MatMul")
    else:
        context.set_context(jit_config={"jit_level": "O0"})
    net_obj = net(z)
    output = net_obj(x, y)
    return output


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_dvm_depend_edge_elimination_pass():
    """
    Feature: test DependEdgeElimination pass case for graph_kernel in Ascend.
    Description: ascend test case, use graph_kernel execute ops.
    Expectation: the result match with close graph_kernel result
    """
    context.set_context(mode=context.GRAPH_MODE)
    x = Tensor(np.random.normal(1, 0.01, (4096, 1024)).astype(np.float16))
    y = Tensor(np.random.normal(1, 0.01, (4096, 2048)).astype(np.float16))
    z = Tensor(np.random.normal(1, 0.01, (1024, 2048)).astype(np.float32))
    expect = get_output(DependNet, x, y, z, False)
    output = get_output(DependNet, x, y, z, True)
    assert np.allclose(expect[0].asnumpy(), output[0].asnumpy(), 1e-3, 1e-3)
    assert np.allclose(expect[1].asnumpy(), output[1].asnumpy(), 1e-3, 1e-3)
