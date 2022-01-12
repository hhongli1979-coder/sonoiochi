# Copyright 2020 Huawei Technologies Co., Ltd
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
from .. import functional as F
from .. import operations as P
from ..composite.multitype_ops.zeros_like_impl import zeros_like
from .grad_base import bprops, bprop_getters


# Unused parameters are placeholders.


@bprops.register("MakeSparseTensor")
def bprop_make_sparse_tensor(indices, values, dense_shape, out, dout):
    """Backpropagator for primitive `MakeSparseTensor`."""
    return zeros_like(indices), F.sparse_tensor_get_values(dout), ()


@bprops.register("SparseTensorGetIndices")
def bprop_sparse_tensor_get_indices(sparse_tensor, out, dout):
    """Backpropagator for primitive `SparseTensorGetIndices`."""
    return (zeros_like(sparse_tensor),)


@bprops.register("SparseTensorGetValues")
def bprop_sparse_tensor_get_values(sparse_tensor, out, dout):
    """Backpropagator for primitive `SparseTensorGetValues`."""
    return F.make_sparse_tensor(F.sparse_tensor_get_indices(sparse_tensor),
                                dout,
                                F.sparse_tensor_get_dense_shape(sparse_tensor))


@bprops.register("SparseTensorGetDenseShape")
def bprop_sparse_tensor_get_dense_shape(sparse_tensor, out, dout):
    """Backpropagator for primitive `SparseTensorGetDenseShape`."""
    return (zeros_like(sparse_tensor),)


@bprop_getters.register(P.SparseSlice)
def get_bprop_sparse_slice(self):
    """Grad definition for `SparseSlice` operation."""
    sparse_slice_grad = G.SparseSliceGrad()

    def bprop(indices, values, shape, start, size, out, dout):
        #输入是算子正向的输入
        #out，表示算子的正向输出。如果是算子是多输出时，out则为一个tuple。 y_indices   y_values   y_shape
        #dout, 反向传播时上游传递来的梯度值, dout的shape和dtype和out的必须保持一致 。如果算子是多输出时，dout也是一个tuple，元组内元素个数与输出个数一样。
        #要返回与输入个数的相同的反向梯度值
        backprop_val_grad = dout[1]
        input_indices = indices
        input_start = start
        new_indices= out[0]

        #get_shape = P.Shape()
        #reshape = P.Reshape()
        val_grad = sparse_slice_grad(backprop_val_grad, input_indices, input_start, new_indices)
        # y_grad = reshape(val_grad, get_shape(values))
        val_grad.set_shape(values.get_shape())

        # (indices, values, shape, start, size)
        return zeros_like(indices), val_grad, zeros_like(shape), zeros_like(start), zeros_like(size)
    return bprop


@bprop_getters.register(P.SparseToDense)
def get_bprop_sparse_to_dense(self):
    """Generate bprop for SparseToDense"""

    def bprop(indices, values, dense_shape, out, dout):
        return zeros_like(indices), F.gather_nd(dout, indices), zeros_like(dense_shape)

    return bprop


@bprop_getters.register(P.SparseTensorDenseMatmul)
def get_bprop_sparse_tensor_dense_matmul(self):
    """Generate bprop for SparseTensorDenseMatmul"""
    adj_s = self.adjoint_st
    adj_d = self.adjoint_dt
    sparse_tensor_dense_mat_mul = P.SparseTensorDenseMatmul(not adj_s)

    def bprop(indices, values, dense_shape, dense, out, dout):
        dense_grad = sparse_tensor_dense_mat_mul(indices, values, dense_shape, dout)
        perm = (1, 0)
        if adj_d:
            dense_grad = F.transpose(dense_grad, perm)
        rows = indices[:, 0]
        cols = indices[:, 1]
        parts_a = F.gather(dout, cols if adj_s else rows, 0)
        parts_b = F.gather(F.transpose(dense, perm) if adj_d else dense, rows if adj_s else cols, 0)
        values_grad = F.reduce_sum(parts_a * parts_b, 1)
        return zeros_like(indices), values_grad, zeros_like(dense_shape), dense_grad
    return bprop
