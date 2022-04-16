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
"""smoke tests for SparseMatrixAdd"""

import os
import pytest
import numpy as np

from mindspore import Tensor, CSRTensor
from mindspore.ops.functional import sparse_matrix_add
from mindspore.common import dtype as mstype

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sparse_matrix_add():
    """
    Feature: Test SparseMatrixAdd.
    Description: Test CSRTensor matrix add.
    Expectation: Success.
    """
    a_indptr = Tensor([0, 1, 2])
    a_indices = Tensor([0, 1])
    a_values = Tensor([1, 2], dtype=mstype.float32)
    shape = (2, 6)
    b_indptr = Tensor([0, 1, 2])
    b_indices = Tensor([0, 1])
    b_values = Tensor([1, 2], dtype=mstype.float32)
    alpha = Tensor(1, mstype.float32)
    beta = Tensor(1, mstype.float32)
    csra = CSRTensor(a_indptr, a_indices, a_values, shape)
    csrb = CSRTensor(b_indptr, b_indices, b_values, shape)
    # C = A + B
    c = sparse_matrix_add(csra, csrb, alpha, beta)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [2.0, 4.0]
    assert np.allclose(c[0].asnumpy(), c_indptr_expected)
    assert np.allclose(c[1].asnumpy(), c_indices_expected)
    assert np.allclose(c[2].asnumpy(), c_values_excpected)
    # C = A - B
    beta = Tensor(-1, mstype.float32)
    c = sparse_matrix_add(csra, csrb, alpha, beta)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [0.0, 0.0]
    assert np.allclose(c[0].asnumpy(), c_indptr_expected)
    assert np.allclose(c[1].asnumpy(), c_indices_expected)
    assert np.allclose(c[2].asnumpy(), c_values_excpected)
