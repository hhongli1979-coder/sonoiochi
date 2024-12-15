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
# ==============================================================================
import numpy as np
from tests.mark_utils import arg_mark
import mindspore as ms
from mindspore import nn, Tensor, Parameter, ops
from .util import Capture, capture

class MatMulAssignAddNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.para = Parameter(Tensor(np.ones([2, 4]).astype(np.float32)), name="update_weight")
        self.matmul = ops.MatMul(transpose_a=True)
        self.assign_add = ops.AssignAdd()

    def construct(self, x, y):
        return self.assign_add(self.para, self.matmul(x, y))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_matmul_assign_add_fusion():
    """
    Feature: MatmulAssignAddFusion.
    Description: Test pass MatmulAssignAddFusion.
    Expectation: No exception and got expected InplaceAddmm.
    """
    ms.set_context(mode=ms.GRAPH_MODE, device_target='Ascend')

    cap = Capture('matmul_assignadd_fusion', 'InplaceAddmm')
    with capture(cap):
        net = MatMulAssignAddNet()
        x = Tensor(np.ones([8, 2]), dtype=ms.bfloat16)
        y = Tensor(np.ones([8, 4]), dtype=ms.bfloat16)
        expect = np.ones([2, 4]).astype(np.float32) * 9
        output = net(x, y)
        assert np.allclose(output.asnumpy(), expect, 1.0e-5, 1.0e-5)

    patterns = ['Default/InplaceAddmm-op']
    cap.check_output(patterns)
