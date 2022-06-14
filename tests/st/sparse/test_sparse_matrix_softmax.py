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
"""smoke tests for SparseMatrixSoftmax"""

import pytest
import numpy as np

from mindspore import Tensor, CSRTensor, context
from mindspore.ops.function import sparse_matrix_softmax
from mindspore.ops.operations.sparse_ops import SparseMatrixSoftmax
from mindspore.common import dtype as mstype
from mindspore.ops.primitive import constexpr
from mindspore.ops.composite import GradOperation
import mindspore.nn as nn

@constexpr
def _make_tensor(a, dtype=mstype.int32):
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
    logits = CSRTensor(a_indptr, a_indices, a_values, shape)
    return logits


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_function_sparse_matrix_softmax():
    """
    Feature: Test function sparse_matrix_softmax.
    Description: Test CSRTensor matrix softmax.
    Expectation: Success.
    """
    context.set_context(mode=context.GRAPH_MODE)
    logits = create_csr_tensor()
    c = sparse_matrix_softmax(logits, mstype.float32)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [2.0, 4.0]
    # assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    # assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    # assert np.allclose(c.values.asnumpy(), c_values_excpected)

    beta = Tensor(-1, mstype.float32)
    c = sparse_matrix_softmax(logits, mstype.float32)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [0.0, 0.0]
    # assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    # assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    # assert np.allclose(c.values.asnumpy(), c_values_excpected)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_graph_sparse_matrix_softmax():
    """
    Feature: Test ops SparseMatrixSoftmax.
    Description: Test CSRTensor matrix softmax.
    Expectation: Success.
    """
    context.set_context(mode=context.GRAPH_MODE)
    logits = create_csr_tensor()
    logits_pointers = _make_tensor([0, logits.values.shape[0]], mstype.int32)
    logits_shape = _make_tensor(logits.shape, mstype.int32)
    sparse_matrix_softmax_op = SparseMatrixSoftmax(mstype.float32)
    c = sparse_matrix_softmax_op(logits_shape, logits_pointers, logits.indptr, logits.indices, logits.values)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [2.0, 4.0]
    # assert np.allclose(c[0].asnumpy(), c_indptr_expected)
    # assert np.allclose(c[2].asnumpy(), c_indices_expected)
    # assert np.allclose(c[3].asnumpy(), c_values_excpected)

    c = sparse_matrix_softmax_op(logits_shape, logits_pointers, logits.indptr, logits.indices, logits.values)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [0.0, 0.0]
    # assert np.allclose(c[0].asnumpy(), c_indptr_expected)
    # assert np.allclose(c[2].asnumpy(), c_indices_expected)
    # assert np.allclose(c[3].asnumpy(), c_values_excpected)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_graph_sparse_matrix_softmax_grad():
    """
    Feature: Test ops SparseMatrixSoftmaxGrad.
    Description: Test CSRTensor matrix softmax grad.
    Expectation: Success.
    """
    context.set_context(mode=context.GRAPH_MODE)
    class Grad(nn.Cell):
        def __init__(self, network):
            super(Grad, self).__init__()
            self.grad = GradOperation(get_all=True, sens_param=True)
            self.network = network
    
        def construct(self, shape, pointer, indptr, indices, values, dout):
            return self.grad(self.network)(shape, pointer, indptr, indices, values, dout)


    class Net(nn.Cell):
        def __init__(self, dtype):
            super(Net, self).__init__()
            self.sparse_matrix_softmax = SparseMatrixSoftmax(dtype)
    
        def construct(self, shape, pointer, indptr, indices, values):
            output = self.sparse_matrix_softmax(shape, pointer, indptr, indices, values)
            return output

    logits = create_csr_tensor()
    logits_pointers = _make_tensor([0, logits.values.shape[0]], mstype.int32)
    logits_shape = _make_tensor(logits_shape[0], mstype.int32)
    network = Net(mstype.float32)
    grad_op = Grad(network)
    dout = Tensor([1,2], dtype=mstype.float32)
    grads = grad_op(logits_shape, logits_pointers, logits.indptr, logits.indices, logits.values, dout)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_pynative_sparse_matrix_softmax():
    """
    Feature: Test Tensor sparse_matrix_softmax.
    Description: Test CSRTensor matrix softmax.
    Expectation: Success.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    logits = create_csr_tensor()
    c = logits.sparse_matrix_softmax(mstype.float32)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [2.0, 4.0]
    # assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    # assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    # assert np.allclose(c.values.asnumpy(), c_values_excpected)

    beta = Tensor(-1, mstype.float32)
    c = logits.sparse_matrix_softmax(mstype.float32)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [0.0, 0.0]
    # assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    # assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    # assert np.allclose(c.values.asnumpy(), c_values_excpected)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_tensor_sparse_matrix_softmax():
    """
    Feature: Test Tensor sparse_matrix_softmax.
    Description: Test CSRTensor matrix softmax.
    Expectation: Success.
    """
    context.set_context(mode=context.GRAPH_MODE)
    logits = create_csr_tensor()
    c = logits.sparse_matrix_softmax(mstype.float32)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [2.0, 4.0]
    # assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    # assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    # assert np.allclose(c.values.asnumpy(), c_values_excpected)

    c = logits.sparse_matrix_softmax(mstype.float32)
    c_indptr_expected = [0, 1, 2]
    c_indices_expected = [0, 1]
    c_values_excpected = [0.0, 0.0]
    # assert np.allclose(c.indptr.asnumpy(), c_indptr_expected)
    # assert np.allclose(c.indices.asnumpy(), c_indices_expected)
    # assert np.allclose(c.values.asnumpy(), c_values_excpected)
