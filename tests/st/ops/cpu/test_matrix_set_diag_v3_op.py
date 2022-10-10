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

from mindspore import nn, Tensor
from mindspore.ops.operations.array_ops import MatrixSetDiagV3
import mindspore.context as context
import mindspore as ms

import pytest
import numpy as np


class Net(nn.Cell):

    def __init__(self, align='RIGHT_LEFT'):
        super(Net, self).__init__()
        self.op = MatrixSetDiagV3(align=align)

    def construct(self, x, diagonal, k):
        return self.op(x, diagonal, k)


@pytest.mark.level10
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
def test_matrix_set_diag_v3_dynamic_shape():
    """
    Feature: MatrixSetDiagV3 dynamic shape operator.
    Description: Compatible with expect.
    Expectation: The result matches numpy.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')
    net = Net()
    input_x_dyn = Tensor(shape=[3, None], dtype=ms.float32)

    diagonal = Tensor(np.array([[0, 9, 1], [6, 5, 8], [1, 2, 3], [4, 5, 0]]),
                      ms.float32)
    k = Tensor(np.array([-1, 2]), ms.int32)

    net.set_inputs(input_x_dyn, diagonal, k)

    x = Tensor(np.array([[7, 7, 7, 7], [7, 7, 7, 7], [7, 7, 7, 7]]),
               ms.float32)

    out = net(x, diagonal, k)
    expect_shape = (3, 4)
    assert out.asnumpy().shape == expect_shape
