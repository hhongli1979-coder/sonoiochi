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

"""bprop primitives"""
from mindspore.ops.operations.sparse_ops import CSRSparseMatrixToSparseTensor
from mindspore.ops.operations.sparse_ops import SparseReorder
from mindspore.ops.operations.sparse_ops import SparseTensorToCSRSparseMatrix
from mindspore.ops.operations.sparse_ops import SparseToDenseV2
from mindspore.ops.operations.sparse_ops import SparseSoftmax
from mindspore.ops.operations.sparse_ops import SparseDenseCwiseAdd
from mindspore.ops.operations.sparse_ops import SparseSegmentSum
from mindspore.ops.operations.sparse_ops import SparseSegmentSumWithNumSegments
from mindspore.ops.operations.sparse_ops import SparseSegmentSqrtN
from mindspore.ops.operations.sparse_ops import SparseSegmentSqrtNWithNumSegments
from mindspore.ops.operations.sparse_ops import CSRSparseMatrixToDense
from mindspore.ops.operations.sparse_ops import SparseMatrixMatMul
# from mindspore.ops.operations.sparse_ops import SparseMatrixTranspose
from mindspore import Tensor
from mindspore.ops.operations.sparse_ops import SparseSegmentMeanWithNumSegments
from mindspore.ops.operations.sparse_ops import SparseDenseCwiseMul
from mindspore.ops.operations.sparse_ops import SparseDenseCwiseDiv
from mindspore.ops.operations.sparse_ops import SparseTensorDenseAdd
from mindspore.common import dtype as mstype
from mindspore import Tensor
from mindspore.ops.primitive import constexpr
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.ops.composite.multitype_ops.zeros_like_impl import zeros_like
from mindspore.ops.operations import _grad_ops as G
from mindspore.ops._grad.grad_base import bprop_getters
from mindspore.ops._utils.utils import is_shape_unknown

# Unused parameters are placeholders.
dyn_shape_op = P.TensorShape()


@bprop_getters.register(SparseDenseCwiseMul)
def get_bprop_sparse_dense_cwise_mul(self):
    """Grad definition for 'SparseDenseCwiseMul' operation"""

    slice_op = P.Slice()
    ones = P.Ones()
    shape = P.Shape()
    cast = P.Cast()
    gather_nd = P.GatherNd()
    size_op = P.Size()
    to_array = P.TupleToArray()
    sparse_tensor_dense_add = SparseTensorDenseAdd()

    def bprop(x1_indices, x1_values, x1_shape, x2, out, dout):
        x2_shape = cast(to_array(shape(x2)), mstype.int64)
        augmented_x2_shape = P.Concat(0)((ones(size_op(x1_shape) - size_op(x2_shape), mstype.int64), x2_shape))
        scaling = x1_shape // augmented_x2_shape
        scaled_indices = x1_indices // scaling
        scaled_indices = cast(slice_op(scaled_indices, [0, size_op(x1_shape) - size_op(x2_shape)], [-1, -1]),
                              mstype.int64)
        dense_vals = gather_nd(x2, scaled_indices)
        dx1 = dout * dense_vals
        dx2_val = dout * x1_values
        dx2 = sparse_tensor_dense_add(scaled_indices, dx2_val, x2_shape, zeros_like(x2))
        d_all = (zeros_like(x1_indices), dx1, zeros_like(x1_shape), dx2)
        return d_all

    return bprop


@bprop_getters.register(SparseDenseCwiseDiv)
def get_bprop_sparse_dense_cwise_div(self):
    """Grad definition for 'SparseDenseCwiseDiv' operation"""

    slice_op = P.Slice()
    ones = P.Ones()
    shape = P.Shape()
    cast = P.Cast()
    gather_nd = P.GatherNd()
    size_op = P.Size()
    to_array = P.TupleToArray()
    sparse_tensor_dense_add = SparseTensorDenseAdd()

    def bprop(x1_indices, x1_values, x1_shape, x2, out, dout):

        x2_shape = cast(to_array(shape(x2)), mstype.int64)
        augmented_x2_shape = P.Concat(0)((ones(size_op(x1_shape) - size_op(x2_shape), mstype.int64), x2_shape))
        scaling = x1_shape // augmented_x2_shape
        scaled_indices = x1_indices // scaling
        scaled_indices = cast(slice_op(scaled_indices, [0, size_op(x1_shape) - size_op(x2_shape)],
                                       [-1, -1]), mstype.int64)
        dense_vals = gather_nd(x2, scaled_indices)
        dx1 = dout / dense_vals
        dense_vals_2 = dense_vals * dense_vals
        w = x1_values / dense_vals_2
        w = (-1) * w
        dx2_val = dout * w
        dx2 = sparse_tensor_dense_add(scaled_indices, dx2_val, x2_shape,
                                      zeros_like(x2))
        d_all = (zeros_like(x1_indices), dx1, zeros_like(x1_shape), dx2)
        return d_all

    return bprop



@constexpr
def _create_tensor(data, dtype):
    return Tensor(data, dtype=dtype)


@bprop_getters.register(SparseSoftmax)
def get_bprop_sparse_softmax(self):
    """Generate bprop for SparseSoftmax"""
    sparse_to_dense = SparseToDenseV2()
    sparse_dense_cwise_add = SparseDenseCwiseAdd()
    reduce_sum = P.ReduceSum(keep_dims=True)
    mul = P.Mul()

    def bprop(indices, values, shape, out, dout):
        default_values = _create_tensor(0, values.dtype)
        out_dout = mul(out, dout)
        sp_product = sparse_to_dense(indices, shape, out_dout, default_values)
        sum_reduced = -reduce_sum(sp_product, -1)
        sp_sum = sparse_dense_cwise_add(indices, dout, shape, sum_reduced)
        grad_x = mul(sp_sum, out)
        return zeros_like(indices), grad_x, zeros_like(shape)

    return bprop


@bprop_getters.register(SparseTensorToCSRSparseMatrix)
def get_bprop_sparse_tensor_to_csr_sparse_matrix(self):
    """Grad definition for 'SparseTensorToCSRSparseMatrix' operation"""
    op = CSRSparseMatrixToSparseTensor()

    def bprop(x_indices, x_values, x_dense_shape, out, dout):
        dx = op(dout[0], dout[1], dout[2], dout[3], dout[4])
        dx_all = (dx[0], dx[1], dx[2])
        return dx_all

    return bprop


@bprop_getters.register(CSRSparseMatrixToSparseTensor)
def get_bprop_csr_sparse_matrix_to_sparse_tensor(self):
    """Grad definition for 'CSRSparseMatrixToSparseTensor' operation"""
    op = SparseTensorToCSRSparseMatrix()

    def bprop(x_dense_shape, x_batch_pointers, x_row_pointers, x_col_indices, x_values, out, dout):
        dx = op(dout[0], dout[1], dout[2])
        dx_all = (dx[0], dx[1], dx[2], dx[3], dx[4])
        return dx_all

    return bprop


@bprop_getters.register(SparseToDenseV2)
def get_bprop_sparse_to_dense_v2(self):
    """Generate bprop for SparseToDenseV2"""

    def bprop(indices, output_shape, values, default_value, out, dout):
        sparse_values_grad = F.gather_nd(dout, indices)
        default_value_grad = F.reduce_sum(dout) - F.reduce_sum(sparse_values_grad)
        result_all = (zeros_like(indices), zeros_like(output_shape), sparse_values_grad, default_value_grad)
        return result_all

    return bprop


@bprop_getters.register(SparseSegmentSqrtN)
def get_bprop_sparse_segment_sqrt_n(self):
    """Grad definition for `SparseSegmentSqrtN` operation."""
    input_grad = G.SparseSegmentSqrtNGrad()
    shape = P.Shape()

    def bprop(x, indices, segment_ids, out, dout):
        shape_x = shape(x)
        if is_shape_unknown(shape_x):
            shape_x = dyn_shape_op(x)
        output_dim0 = P.Cast()(shape_x[0], mstype.int32)
        indices = F.cast(indices, mstype.int32)
        segment_ids = F.cast(segment_ids, mstype.int32)
        dx = input_grad(dout, indices, segment_ids, output_dim0)
        all_d = (dx, zeros_like(indices), zeros_like(segment_ids))
        return all_d

    return bprop


@bprop_getters.register(SparseSegmentSqrtNWithNumSegments)
def get_bprop_sparse_segment_sqrt_n_with_num_segments(self):
    """Grad definition for `SparseSegmentSqrtNWithNumSegments` operation."""
    input_grad = G.SparseSegmentSqrtNGrad()
    shape = P.Shape()

    def bprop(x, indices, segment_ids, num_segments, out, dout):
        shape_x = shape(x)
        if is_shape_unknown(shape_x):
            shape_x = dyn_shape_op(x)
        output_dim0 = P.Cast()(shape_x[0], mstype.int32)
        indices = F.cast(indices, mstype.int32)
        segment_ids = F.cast(segment_ids, mstype.int32)
        dx = input_grad(dout, indices, segment_ids, output_dim0)
        all_d = (dx, zeros_like(indices), zeros_like(segment_ids), zeros_like(num_segments))
        return all_d

    return bprop


@bprop_getters.register(SparseSegmentSum)
def get_bprop_sparse_segment_sum(self):
    """Grad definition for `SparseSegmentSum` operation."""
    input_grad = G.SparseSegmentSumGrad()
    shape = P.Shape()

    def bprop(x, indices, segment_ids, out, dout):
        shape_x = shape(x)
        if is_shape_unknown(shape_x):
            shape_x = dyn_shape_op(x)
        output_dim0 = P.Cast()(shape_x[0], mstype.int32)
        indices = F.cast(indices, mstype.int32)
        segment_ids = F.cast(segment_ids, mstype.int32)
        dx = input_grad(dout, indices, segment_ids, output_dim0)
        all_d = (dx, zeros_like(indices), zeros_like(segment_ids))
        return all_d

    return bprop


@bprop_getters.register(SparseSegmentSumWithNumSegments)
def get_bprop_sparse_segment_sum_with_num_segments(self):
    """Grad definition for `SparseSegmentSumWithNumSegments` operation."""
    input_grad = G.SparseSegmentSumGrad()
    shape = P.Shape()

    def bprop(x, indices, segment_ids, num_segments, out, dout):
        shape_x = shape(x)
        if is_shape_unknown(shape_x):
            shape_x = dyn_shape_op(x)
        output_dim0 = P.Cast()(shape_x[0], mstype.int32)
        indices = F.cast(indices, mstype.int32)
        segment_ids = F.cast(segment_ids, mstype.int32)
        dx = input_grad(dout, indices, segment_ids, output_dim0)
        all_d = (dx, zeros_like(indices), zeros_like(segment_ids), zeros_like(num_segments))
        return all_d

    return bprop


@bprop_getters.register(SparseMatrixMatMul)
def get_bprop_sparse_matrix_mat_mul(self):
    """Grad definition for sparse_matrix_mat_mul op."""
    # conj = P.Conj()
    sparse_tensor_to_csr_sparse_matrix = SparseTensorToCSRSparseMatrix()
    # sparse_transpose = SparseMatrixTranspose(False)

    t_x1 = self.transpose_x1
    t_x2 = self.transpose_x2
    adj_x1 = self.adjoint_x1
    adj_x2 = self.adjoint_x2
    conjugate_output = self.conjugate_output
    transpose_output = self.transpose_output

    def bprop(x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values, x2_dense, out, dout):
        
        def _PrunedDenseMatrixMultiplication(
                                             a,
                                             b,
                                             indices,
                                             transpose_x1=False,
                                             adjoint_x1=False,
                                             transpose_x2=False,
                                             adjoint_x2=False):

            transpose_x1 = transpose_x1 or adjoint_x1
            transpose_x2 = transpose_x2 or adjoint_x2

            # a = conj(a) if adjoint_x1 else a
            # b = conj(b) if adjoint_x2 else b

            rank = len(a.shape)
            dense_shape = (a.shape[-1] if transpose_x1 else a.shape[-2],
                           b.shape[-2] if transpose_x2 else b.shape[-1])

            if rank == 2:
                rows = indices[:, 0]
                cols = indices[:, 1]
                transpose = P.Transpose()
                gather_op = P.Gather()

                a_rows = gather_op(transpose(a,(1,0)) if transpose_x1 else a, rows, 0)
                b_cols = gather_op(b if transpose_x2 else transpose(b,(1,0)), cols, 0)
                values = P.ReduceSum()(a_rows * b_cols, 1)
                return sparse_tensor_to_csr_sparse_matrix(indices, values, Tensor(dense_shape))
            else :
                dense_shape = (a.shape[0],) + dense_shape
                rows = indices[:, :2]
                cols = P.Stack(axis=1)([indices[:, 0], indices[:, 2]])
                transpose = P.Transpose()
                gather_op = P.GatherNd()
                a_rows = gather_op(transpose(a, (0, 2, 1)) if transpose_x1 else a, rows)
                b_cols = gather_op(b if transpose_x2 else transpose(b, (0, 2, 1)), cols)
                values = P.ReduceSum()(a_rows * b_cols, 1)
                return sparse_tensor_to_csr_sparse_matrix(indices, values, Tensor(dense_shape))



        def matmul(x, y, **kwargs):  # pylint: disable=invalid-name
            indices = CSRSparseMatrixToSparseTensor()(
                x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values)[0]

            return _PrunedDenseMatrixMultiplication(
                x,
                y,
                indices,
                **kwargs)

        b = x2_dense
        x1_grad = []
        x2_dense_grad = []

        if conjugate_output:
            # grad = conj(dout)
            grad = dout
        else:
            grad = dout
        if not transpose_output:
            if not adj_x1 and not adj_x2:
                # x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values = sparse_transpose(
                #     x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values)
                # b = conj(b)
                if not t_x1:
                    x1_grad = matmul(grad, b, transpose_x2=not t_x2)
                else:
                    x1_grad = matmul(b, grad, transpose_x1=t_x2, transpose_x2=True)
                x2_dense_grad = SparseMatrixMatMul(transpose_x1=not t_x1,transpose_output=t_x2)(
                    x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values,
                    dout)
            elif not t_x1 and not t_x2:
                if not adj_x1:
                    x1_grad = matmul(grad, b, adjoint_x2=not adj_x2)
                else:
                    x1_grad = matmul(b, grad, adjoint_x1=adj_x2, adjoint_x2=True)
                x2_dense_grad = SparseMatrixMatMul(adjoint_x1=not adj_x1,
                                                   transpose_output=adj_x2,
                                                   conjugate_output=adj_x2)(
                    x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values,
                    dout)
            elif adj_x1 and t_x2:
                x1_grad = matmul(b, grad, transpose_x1=True, adjoint_x2=True)
                x2_dense_grad = SparseMatrixMatMul(transpose_output=True)(
                    x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values,
                    dout)
            elif t_x1 and adj_x2:
                x1_grad = matmul(b, grad, transpose_x1=True, transpose_x2=True)
                x2_dense_grad = SparseMatrixMatMul(transpose_output=True, conjugate_output=True)(
                    x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values,
                    dout)
        else:
            if not adj_x1 and not adj_x2:
                # x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values = sparse_transpose(
                #     x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values)
                # b = conj(b)
                if not t_x1:
                    x1_grad = matmul(grad, b, transpose_x1=True, transpose_x2=not t_x2)
                else:
                    x1_grad = matmul(b, grad, transpose_x1=t_x2)
                x2_dense_grad = SparseMatrixMatMul(transpose_x1=not t_x1, transpose_x2=True, transpose_output=t_x2)(
                    x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values,
                    dout)
                    
            elif not t_x1 and not t_x2:
                if not adj_x1:
                    x1_grad = matmul(grad, b, transpose_x1=True, adjoint_x2=not adj_x2)
                else:
                    # x1_grad = matmul(b, conj(grad), adjoint_x1=adj_x2)
                    x1_grad = matmul(b, grad, adjoint_x1=adj_x2)
                x2_dense_grad = SparseMatrixMatMul(adjoint_x1=not adj_x1,
                                                   transpose_x2=True,
                                                   transpose_output=adj_x2,
                                                   conjugate_output=adj_x2)(
                    x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values,dout)

            elif adj_x1 and t_x2:
                # x1_grad = matmul(b, conj(grad), transpose_x1=True)
                x1_grad = matmul(b, grad, transpose_x1=True)
                x2_dense_grad = SparseMatrixMatMul(transpose_x2=True, transpose_output=True)(
                    x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values,
                    dout)
                    
            elif t_x1 and adj_x2:
                x1_grad = matmul(b, grad, transpose_x1=True)
                x2_dense_grad = SparseMatrixMatMul(adjoint_x2=True, transpose_output=True)(
                    x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values,
                    dout)
                    
        return (x1_grad[0], x1_grad[1], x1_grad[2], x1_grad[3], x1_grad[4],  x2_dense_grad)
    return bprop


@bprop_getters.register(SparseSegmentMeanWithNumSegments)
def get_bprop_sparse_segment_mean_with_num_segments(self):
    """Grad definition for `SparseSegmentMeanWithNumSegments` operation."""
    input_grad = G.SparseSegmentMeanGrad()
    shape = P.Shape()

    def bprop(x, indices, segment_ids, num_segments, out, dout):
        x_shp = shape(x)
        if is_shape_unknown(x_shp):
            x_shp = dyn_shape_op(x)
            output_dim0 = F.cast(x_shp[0], mstype.int32)
        else:
            output_dim0 = F.scalar_to_tensor(x_shp[0], mstype.int32)
        indices = F.cast(indices, mstype.int32)
        segment_ids = F.cast(segment_ids, mstype.int32)
        dx = input_grad(dout, indices, segment_ids, output_dim0)
        all_d = (dx, zeros_like(indices), zeros_like(segment_ids), zeros_like(num_segments))
        return all_d

    return bprop


@bprop_getters.register(SparseReorder)
def get_bprop_sparse_reorder(self):
    """Grad definition for `SparseReorder` operation."""
    sparse_reorder_op = SparseReorder()
    range_op = P.Range()
    gather_op = P.Gather()

    def bprop(indices, values, shape, out, dout):
        num_entries = F.shape(indices)[0]
        start = Tensor(0, dtype=mstype.int32)
        limit = Tensor(num_entries, dtype=mstype.int32)
        delta = Tensor(1, dtype=mstype.int32)
        entry_indices = range_op(start, limit, delta)
        output = sparse_reorder_op(indices, entry_indices, shape)
        inverted_permutation = F.sort(output[1].astype(mstype.float32))[1]
        axis = 0
        return None, gather_op(dout[1], inverted_permutation, axis), None

    return bprop


@bprop_getters.register(SparseReorder)
def get_bprop_sparse_reorder(self):
    """Grad definition for `SparseReorder` operation."""
    sparse_reorder_op = SparseReorder()
    range_op = P.Range()
    gather_op = P.Gather()
    def bprop(indices, values, shape, out, dout):
        num_entries = F.shape(indices)[0]
        start = Tensor(0, dtype=mstype.int32)
        limit = Tensor(num_entries, dtype=mstype.int32)
        delta = Tensor(1, dtype=mstype.int32)
        entry_indices = range_op(start, limit, delta)
        output = sparse_reorder_op(indices, entry_indices, shape)
        inverted_permutation = F.sort(output[1].astype(mstype.float32))[1]
        axis = 0
        return None, gather_op(dout[1], inverted_permutation, axis), None
    return bprop
