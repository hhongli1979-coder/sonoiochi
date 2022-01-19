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
import scipy

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

class Net(nn.Cell):
    def __init__(self, lower=True, adjoint=False):
        super(Net, self).__init__()
        self.matrix_triangular_solve = P.MatrixTriangularSolve(lower=lower, adjoint=adjoint)

    def construct(self, matrix, rhs):
        return self.matrix_triangular_solve(matrix, rhs)


matrix = np.array([[1, 0, 0], [1, 2, 0], [3, 2, 1]])
rhs = np.array([1, 5, 10])

def test():
    matrix_tensor = Tensor(matrix, dtype=mstype.float32)
    rhs_tensor = Tensor(rhs, dtype=mstype.float32)
    net = Net(lower=True, adjoint=False)
    output = net(matrix_tensor, rhs_tensor)

    expected = scipy.linalg.triangular_solve(matrix, rhs, lower=True)

    # check
    print(matrix)
    print(rhs)
    print(expected)
    print(output.asnumpy())

    assert np.array_equal(output.asnumpy(), expected)