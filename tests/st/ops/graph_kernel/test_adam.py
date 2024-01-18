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
import pytest
import mindspore.context as context
from mindspore import Tensor, Parameter
from mindspore.nn import Cell
import mindspore.ops.operations as P


class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.apply_adam = P.Adam()
        self.var = Parameter(Tensor(np.ones([2, 2]).astype(np.float32)), name="var")
        self.m = Parameter(Tensor(np.ones([2, 2]).astype(np.float32)), name="m")
        self.v = Parameter(Tensor(np.ones([2, 2]).astype(np.float32)), name="v")
    def construct(self, grad):
        out = self.apply_adam(self.var, self.m, self.v, 0.9, 0.999, 0.001, 0.9, 0.999, 1e-8, grad)
        return out


def get_output(grad, enable_graph_kernel):
    context.set_context(enable_graph_kernel=enable_graph_kernel)
    net = Net()
    net(grad)
    return net.var.asnumpy()


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_basic_cpu():
    """
    Feature: Graph Kernel expander
    Description: Verify Adam expander in CPU
    Expectation: No exception
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    grad = Tensor(np.ones([2, 2]).astype(np.float32))
    expect = get_output(grad, False)
    output = get_output(grad, True)
    assert np.allclose(expect, output, 1.e-4, 1.e-7)
