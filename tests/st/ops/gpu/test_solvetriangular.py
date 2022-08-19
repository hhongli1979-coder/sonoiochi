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
import pytest
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops.operations.math_ops import SolveTriangular
from mindspore.ops import composite as c


class SolveTriangularNet(nn.Cell):
    def __init__(self, lower=True):
        super(SolveTriangularNet, self).__init__()
        self.net = SolveTriangular(lower=lower)

    def construct(self, a, b):
        out = self.net(a, b)
        return out


class SolveTriangularGradNet(nn.Cell):
    def __init__(self, network):
        super(SolveTriangularGradNet, self).__init__()
        self.grad = c.GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, a, b, dout):
        out = self.grad(self.network)(a, b, dout)
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_solve_triangular_2d():
    """
    Feature: ALL TO ALL
    Description:  test cases for [N x N] X [N X 1]
    Expectation: the result match scipy
    """
    context.set_context(mode=context.GRAPH_MODE)
    a = Tensor(np.array([[3, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]], dtype=np.float32))
    b = Tensor(np.array([4, 2, 4, 2], dtype=np.float32))
    net = SolveTriangularNet()
    res = net(a, b)
    expected = np.array([1.33333337e+00, -6.66666746e-01, 2.66666651e+00, -1.33333313e+00], dtype=np.float32)
    assert np.allclose(res.asnumpy(), expected, 10-4, 10-4)
    grad_a_expected = np.array([[1.18518496e+00, -0.00000000e+00, -0.00000000e+00, -0.00000000e+00],
                                [-8.88888538e-01, 4.44444299e-01, -0.00000000e+00, -0.00000000e+00],
                                [-5.33333302e+00, 2.66666675e+00, -1.06666651e+01, -0.00000000e+00],
                                [1.77777755e+00, -8.88888836e-01, 3.55555487e+00, -1.77777719e+00]], dtype=np.float32)
    grad_b_expected = np.array([-8.88888657e-01, 6.66666389e-01, 3.99999952e+00, -1.33333313e+00], dtype=np.float32)
    grad_net = SolveTriangularGradNet(net)
    gout = grad_net(a, b, Tensor(expected))
    assert np.allclose(gout[0].asnumpy(), grad_a_expected, 10-4, 10-4)
    assert np.allclose(gout[1].asnumpy(), grad_b_expected, 10-4, 10-4)
