# Copyright 2022 Huawei Technologies Co., Ltd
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

from mindspore.ops.operations import _grad_ops as G
from mindspore import nn
from mindspore import context
from mindspore import Tensor
from mindspore import dtype


class TestNetwork(nn.Cell):
    """
    Feature: CPU operation.
    Description: Test of CPU operation: DeformableOffsetsGrad
    Expectation: No exception raised.
    """

    def __init__(self):
        super(TestNetwork, self).__init__()
        stride = (1, 1, 1, 1)
        pad = (0, 0, 0, 0)
        ksize = (2, 2)
        self.deformable_offsets_grad_op = G.DeformableOffsetsGrad(stride, pad, ksize)

    def construct(self, dout, x, offsets):
        output = self.deformable_offsets_grad_op(dout, x, offsets)
        return output


def test_grad_infer():
    context.set_context(save_graphs=True, save_graphs_path="./graph_ir")
    dout = Tensor(np.ones([1, 1, 4, 4]), dtype.float32)
    x = Tensor(np.ones([1, 1, 2, 2]), dtype.float32)
    offsets = Tensor(np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
                               0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
                               0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
                               0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]).astype(np.float32).reshape(
        [1, 12, 2, 2]))
    net = TestNetwork()
    grad = net(dout, x, offsets)
    print("grad_x:", grad[0])
    print("grad_offset:", grad[1])
    return grad
