# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
"""Sparse related tools."""
from __future__ import absolute_import

import mindspore as ms
from mindspore.ops import operations as P
from mindspore.nn.cell import Cell
from mindspore.common import CSRTensor


class SparseToDense(Cell):
    """
    Converts a sparse tensor(COOTensor) into dense.

    In Python, for the ease of use, three tensors are collected into a SparseTensor class.
    MindSpore uses three independent dense tensors: indices, value and dense shape to represent the sparse tensor.
    Separate indexes, values and dense shape tensors can be wrapped in a Sparse Tensor object
    before :class:`mindspore.ops.SparseToDense` is called.

    Inputs:
        - **coo_tensor** (:class:`mindspore.COOTensor`) - the sparse COOTensor to convert.

    Outputs:
        Tensor, converted from sparse tensor.

    Raises:
        TypeError: If `sparse_tensor.indices` is not a Tensor.
        TypeError: If `sparse_tensor.values` is not a Tensor.
        TypeError: If `sparse_tensor.shape` is not a tuple.

    Supported Platforms:
        ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import Tensor, COOTensor
        >>> import mindspore.nn as nn
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> indices = Tensor([[0, 1], [1, 2]])
        >>> values = Tensor([1, 2], dtype=ms.int32)
        >>> dense_shape = (3, 4)
        >>> class Net(nn.Cell):
        ...     def __init__(self, dense_shape):
        ...         super(Net, self).__init__()
        ...         self.dense_shape = dense_shape
        ...         self.op = nn.SparseToDense()
        ...
        ...     def construct(self, indices, values):
        ...         x = COOTensor(indices, values, self.dense_shape)
        ...         return self.op(x)
        ...
        >>> print(Net(dense_shape)(indices, values))
        [[0 1 0 0]
         [0 0 2 0]
         [0 0 0 0]]
    """

    def __init__(self):
        """Initialize SparseToDense."""
        super(SparseToDense, self).__init__()
        self.sparse_to_dense = P.SparseToDense()

    def construct(self, sparse_tensor):
        return self.sparse_to_dense(sparse_tensor.indices,
                                    sparse_tensor.values,
                                    sparse_tensor.shape)


class SparseTensorDenseMatmul(Cell):
    """
    Multiplies sparse matrix `a` and dense matrix `b`.
    The rank of sparse matrix and dense matrix must be equal to `2`.

    Args:
        adjoint_st (bool): If true, sparse tensor is transposed before multiplication. Default: False.
        adjoint_dt (bool): If true, dense tensor is transposed before multiplication. Default: False.

    Inputs:
        - **indices** (Tensor) - A 2-D Tensor, represents the position of the element in the sparse tensor.
          Support int32, int64, each element value should be non-negative. The shape is :math:`(n, 2)`.
        - **values** (Tensor) - A 1-D Tensor, represents the value corresponding to the position in the `indices`.
          Support float16, float32, float64, int32, int64. The shape should be :math:`(n,)`.
        - **sparse_shape** (tuple) - A positive int tuple which specifies the shape of sparse tensor,
          should have 2 elements, represent sparse tensor shape is :math:`(N, C)`.
        - **dense** (Tensor) - A 2-D Tensor, the dtype is same as `values`.
          If `adjoint_st` is False and `adjoint_dt` is False, the shape must be :math:`(C, M)`.
          If `adjoint_st` is False and `adjoint_dt` is True, the shape must be :math:`(M, C)`.
          If `adjoint_st` is True and `adjoint_dt` is False, the shape must be :math:`(N, M)`.
          If `adjoint_st` is True and `adjoint_dt` is True, the shape must be :math:`(M, N)`.

    Outputs:
        Tensor, the dtype is the same as `values`.
        If `adjoint_st` is False, the shape is :math:`(N, M)`.
        If `adjoint_st` is True, the shape is :math:`(C, M)`.

    Raises:
        TypeError: If the type of `adjoint_st` or `adjoint_dt` is not bool, or the dtype of `indices`,
            dtype of `values` and dtype of `dense` don't meet the parameter description.
        ValueError: If `sparse_shape`, shape of `indices`, shape of `values`,
            and shape of `dense` don't meet the parameter description.

    Supported Platforms:
        ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import Tensor
        >>> from mindspore import nn
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=ms.int32)
        >>> values = Tensor([1, 2], dtype=ms.float32)
        >>> sparse_shape = (3, 4)
        >>> dense = Tensor([[1, 1], [2, 2], [3, 3], [4, 4]], dtype=ms.float32)
        >>> sparse_dense_matmul = nn.SparseTensorDenseMatmul()
        >>> out = sparse_dense_matmul(indices, values, sparse_shape, dense)
        >>> print(out)
        [[2. 2.]
         [6. 6.]
         [0. 0.]]
    """

    def __init__(self, adjoint_st=False, adjoint_dt=False):
        """Initialize SparseTensorDenseMatmul"""
        super(SparseTensorDenseMatmul, self).__init__()
        self.adj_st = adjoint_st
        self.adj_dt = adjoint_dt
        self.sparse_dense_matmul = P.SparseTensorDenseMatmul(adjoint_st=self.adj_st, adjoint_dt=self.adj_dt)

    def construct(self, indices, values, sparse_shape, dense):
        return self.sparse_dense_matmul(indices, values, sparse_shape, dense)


class SparseMatrixMul:
    """
    Element-wise multiplication of a CSR sparse matrix with a dense tensor.

    Inputs:
        - **x1_dense_shape** (tuple) - A 1-D tuple represents the dense form shape of the input CSR sparse matrix.
        - **x1_batch_pointers** (Tensor) - A 1-D Tensor. Supposing the input CSR sparse matrix is of
          batch size `n`, it should have shape :math:`(n+1,)`, while the `i`-th element of which stores
          acummulated counts of non-zero values of the first `i - 1` batches.
        - **x1_row_pointers** (Tensor) - A 1-D Tensor. Supposing the input CSR sparse matrix is of
          batch size `n` and row number `m`, it can be divided into `n` parts, each part of length
          `m + 1`. The `i`-th element of each :math:`(m+1,)` vector stores acummulated counts of
          non-zero values of the first `i - 1` rows in the corresponding batch.
        - **x1_col_indices** (Tensor) - A 1-D Tensor. It represents column indices of the non-zero values
          in the input CSR sparse matrix.
        - **x1_values** (Tensor) - A 1-D Tensor. It represents all the non-zero values in the input CSR sparse matrix.
        - **x2_dense** (Tensor) - A Dense Tensor.

    Outputs:
        - **y1_dense_shape** (tuple) - A tuple.
        - **y1_batch_pointers** (Tensor) - A Tensor.
        - **y1_row_pointers** (Tensor) - A Tensor.
        - **y1_col_indices** (Tensor) - A Tensor.
        - **y1_values** (Tensor) - A Tensor.
    Raises:
        TypeError: If the type of any input is not Tensor, or the 'x1_dense_shape' is not a 1-D tuple with length 2,
            or x1_* can not instantiate a CSRTensor.
        ValueError: If `sparse_shape`, shape of `indices`, shape of `values`,
            and shape of `dense` don't satisfy the parameter description.

    Supported Platforms:
        ``GPU`` ``CPU``

    Examples:
        >>> import mindspore.nn as nn
        >>> import mindspore.common.dtype as mstype
        >>> from mindspore import Tensor
        >>> from mindspore.ops.operations.sparse_ops import SparseMatrixMul
        >>> class Net(nn.Cell):
        ...     def __init__(self):
        ...         super(Net, self).__init__()
        ...         self.op = SparseMatrixMul()
        ...
        ...     def construct(self, a_shape, a_batch_pointer, a_indptr, a_indices, a_values, b):
        ...         return self.op(a_shape, a_batch_pointer, a_indptr, a_indices, a_values, b)
        >>> a_indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> a_indices = Tensor([1, 2], dtype=mstype.int32)
        >>> a_values = Tensor([3, 2], dtype=mstype.float32)
        >>> a_pointers = Tensor([0, a_values.shape[0]], dtype=mstype.int32)
        >>> shape = (3, 4)
        >>> b = Tensor([[0, 1, 2, 0], [0, 0, 2, 0], [1, 0, 0, 0]], dtype=mstype.float32)
        >>> out = Net()(shape, a_pointers, a_indptr, a_indices, a_values, b)
        >>> print(out)
        ((3,4),
         Tensor(shape=[2], dtype=Int32, value = [0, 2]),
         Tensor(shape=[4], dtype=Int32, value = [0, 1, 2, 2]),
         Tensor(shape=[2], dtype=Int32, value = [1, 2]),
         Tensor(shape=[2], dtype=Float32, value = [3.00000000e+00, 4.00000000e+00]))
    """

    def __init__(self):
        """Initialize for SparseMatrixMul"""
        super(SparseMatrixMul, self).__init__()
        self.ctx = ms.get_context("device_target")

    def __call__(self, x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values, x2_dense):
        return self.construct(x1_dense_shape, x1_batch_pointers, x1_row_pointers,
                              x1_col_indices, x1_values, x2_dense)

    def construct(self, x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values, x2_dense):
        """Defines the computation to be performed"""
        if len(x1_dense_shape) != 2:
            raise TypeError(f"Expect input `x1_dense_shape` to be a 1-D tuple with length 2, but got "
                            f"{len(x1_dense_shape)}")
        csr_tensor = CSRTensor(indptr=x1_row_pointers, indices=x1_col_indices, values=x1_values,
                               shape=x1_dense_shape)
        if self.ctx == "CPU":
            eff_tensor = csr_tensor.to_dense()
        elif self.ctx == "GPU":
            eff_tensor = csr_tensor.to_coo()
        else:
            eff_tensor = csr_tensor.to_dense()
        res = eff_tensor * x2_dense
        res_csr = res.to_csr()
        csr_result = (x1_dense_shape, x1_batch_pointers, res_csr.indptr, res_csr.indices, res_csr.values)
        return csr_result
