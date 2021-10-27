# Copyright 2021 Huawei Technologies Co., Ltd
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
"""test for SolveTriangular"""

import pytest
import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import PrimitiveWithInfer, prim_attr_register
from mindspore._checkparam import Validator as validator

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
np.random.seed(0)


class Eigh(PrimitiveWithInfer):
    """
    Eigh decomposition
    Ax = lambda * x
    """

    @prim_attr_register
    def __init__(self, compute_eigenvectors):
        super().__init__(name="Eigh")
        self.init_prim_io_names(inputs=['A'], outputs=['output', 'output_v'])
        self.compute_eigenvectors = validator.check_value_type(
            "compute_eigenvectors", compute_eigenvectors, [bool], self.name)

    def __infer__(self, A):
        return {
            'shape': ((A['shape'][0],), (A['shape'][0], A['shape'][0])),
            'dtype': (A['dtype'], A['dtype']),
            'value': None
        }


class EighNet(nn.Cell):
    def __init__(self, b):
        super(EighNet, self).__init__()
        self.b = b
        self.eigh = Eigh(b)

    def construct(self, A):
        r = self.eigh(A)
        if self.b:
            return (r[0], r[1])
        return (r[0],)


def match(v, v_, error=0):
    if error > 0:
        np.testing.assert_almost_equal(v, v_, decimal=error)
    else:
        np.testing.assert_equal(v, v_)


@pytest.mark.platform_x86_cpu
def test_eigh_net():
    """
    Feature: ALL To ALL
    Description: test cases for eigen decomposition test cases for Ax= lambda * x /( A- lambda * E)X=0
    Expectation: the result match to numpy
    """
    A = [[6, 3, 1, 5], [3, 0, 5, 1], [1, 5, 6, 2], [5, 1, 2, 2]]
    tensor_a = Tensor(np.array(A).astype(np.float32))
    msp_eigh = EighNet(True)
    msp_v, msp_vv = msp_eigh(tensor_a)
    np.allclose(A @ msp_v.asnumpy() - msp_v.asnumpy() @ msp_vv.asnumpy(), np.zeros((4, 4)))

    n = 6
    B = np.random.rand(n, n)
    tensor_b = Tensor(np.array(B).astype(np.float64))
    msp_eigh = EighNet(True)
    msp_v, msp_vv = msp_eigh(tensor_b)
    np.allclose(B @ msp_v.asnumpy() - msp_v.asnumpy() @ msp_vv.asnumpy(), np.zeros((n, n)))

    tensor_b = Tensor(np.array(B).astype(np.float64))
    msp_eigh = EighNet(False)
    msp_v2, = msp_eigh(tensor_b)
    np.testing.assert_almost_equal(np.sort(msp_v.asnumpy()), np.sort(msp_v2.asnumpy()))
