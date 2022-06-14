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
"""smoke tests for SparseMatrixMul"""

from MindSpore.mindspore.python.mindspore._extends.parse.standard_method import csr_abs
import pytest
import numpy as np

from mindspore import Tensor, CSRTensor, context
from mindspore.ops.function import sparse_matrix_mul
from mindspore.ops.operations.sparse_ops import SparseMatrixMul
from mindspore.common import dtype as mstype
from mindspore.ops.primitive import constexpr


@constexpr
def _make_tensor(a, dtype=mstype.int64):
    """Converts the input to tensor."""
    if not isinstance(a, (list, tuple, int, float, bool)):
        raise TypeError("input data must be `int`, `float`, `bool`, `list` or `tuple`")
    if isinstance(a, (list, tuple)):
        a = np.asarray(a)
        if a.dtype is np.dtype('object'):
            raise ValueError('Input array must have the same size across all dimensions.')
    return Tensor(a, dtype)


def create_csr_tensor():
    a_indptr = Tensor([0, 1, 2], dtype=mstype.int32)
    a_indices = Tensor([0, 1], dtype=mstype.int32)
    a_values = Tensor([1, 2], dtype=mstype.float32)
    shape = (2, 6)
    csra = CSRTensor(a_indptr, a_indices, a_values, shape)
    return csra


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_function_sparse_matrix_mul():
    """
    Feature: Test function sparse_matrix_mul.
    Description: Test CSRTensor matrix mul.
    Expectation: Success.
    """
    context.set_context(mode=context.GRAPH_MODE)
    b = Tensor(2, mstype.float32)
    csra = create_csr_tensor()
    c = sparse_matrix_mul(csra, b)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [2.0, 4.0]
    assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    assert np.allclose(c.values.asnumpy(), c_values_excpected)

    b = Tensor(0, mstype.float32)
    c = sparse_matrix_mul(csra, b)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [0.0, 0.0]
    assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    assert np.allclose(c.values.asnumpy(), c_values_excpected)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_graph_sparse_matrix_mul():
    """
    Feature: Test ops SparseMatrixMul.
    Description: Test CSRTensor matrix mul.
    Expectation: Success.
    """
    context.set_context(mode=context.GRAPH_MODE)
    b = Tensor(2, mstype.float32)
    csra = create_csr_tensor()
    csra_pointers = _make_tensor([0, csra.values.shape[0]], mstype.int32)
    csra_shape = _make_tensor(csra.shape, mstype.int32)
    sparse_matrix_mul_op = SparseMatrixMul()
    c = sparse_matrix_mul_op(csra_shape, csra_pointers, csra.indptr, csra.indices, csra.values, b)

    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [2.0, 4.0]
    assert np.allclose(c[0].asnumpy(), c_indptr_expected)
    assert np.allclose(c[2].asnumpy(), c_indices_expected)
    assert np.allclose(c[3].asnumpy(), c_values_excpected)

    b = Tensor(0, mstype.float32)
    c = sparse_matrix_mul_op(csra_shape, csra_pointers, csra.indptr, csra.indices, csra.values, b)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [0.0, 0.0]
    assert np.allclose(c[0].asnumpy(), c_indptr_expected)
    assert np.allclose(c[2].asnumpy(), c_indices_expected)
    assert np.allclose(c[3].asnumpy(), c_values_excpected)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_pynative_sparse_matrix_mul():
    """
    Feature: Test Tensor sparse_matrix_mul.
    Description: Test CSRTensor matrix mul.
    Expectation: Success.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    b = Tensor(2, mstype.float32)
    csra = create_csr_tensor()
    c = csra.sparse_matrix_mul(b)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [2.0, 4.0]
    assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    assert np.allclose(c.values.asnumpy(), c_values_excpected)

    b = Tensor(0, mstype.float32)
    c = csra.sparse_matrix_mul(b)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [0.0, 0.0]
    assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    assert np.allclose(c.values.asnumpy(), c_values_excpected)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_tensor_sparse_matrix_mul():
    """
    Feature: Test Tensor sparse_matrix_mul.
    Description: Test CSRTensor matrix mul.
    Expectation: Success.
    """
    context.set_context(mode=context.GRAPH_MODE)
    b = Tensor(1, mstype.float32)
    csra = create_csr_tensor()
    c = csra.sparse_matrix_mul(b)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [2.0, 4.0]
    assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    assert np.allclose(c.values.asnumpy(), c_values_excpected)

    b = Tensor(0, mstype.float32)
    c = csra.sparse_matrix_mul(b)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [0.0, 0.0]
    assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    assert np.allclose(c.values.asnumpy(), c_values_excpected)
