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

"""array_ops"""

from .._grad.grad_base import bprop_getters
from ..composite.multitype_ops.zeros_like_impl import zeros_like
from .. import operations as P

@bprop_getters.register(P.TensorScatterSub)
def get_bprop_tensor_scatter_sub(self):
    """Generate bprop for TensorScatterSub"""
    gather_nd = P.GatherNd()

    def bprop(x, indices, update, out, dout):
        update_grad = gather_nd(dout, indices)
        return dout, zeros_like(indices), update_grad

    return bprop


@bprop_getters.register(P.TensorScatterMax)
def get_bprop_tensor_scatter_max(self):
    """Generate bprop for TensorScatterMax"""
    gather_nd = P.GatherNd()
    select = P.Select()
    equal = P.Equal()

    def bprop(x, indices, update, out, dout):
        select_condition = equal(x, out)
        dx = select(select_condition, dout, zeros_like(x))

        possibly_updated_values = gather_nd(out, indices)
        update_loss = gather_nd(dout, indices)
        select_condition = equal(possibly_updated_values, update)
        dupdate = select(select_condition, update_loss, zeros_like(update))

        return dx, zeros_like(indices), dupdate

    return bprop


@bprop_getters.register(P.TensorScatterMin)
def get_bprop_tensor_scatter_min(self):
    """Generate bprop for TensorScatterMin"""
    gather_nd = P.GatherNd()
    select = P.Select()
    equal = P.Equal()

    def bprop(x, indices, update, out, dout):
        select_condition = equal(x, out)
        dx = select(select_condition, dout, zeros_like(x))

        possibly_updated_values = gather_nd(out, indices)
        update_loss = gather_nd(dout, indices)
        select_condition = equal(possibly_updated_values, update)
        dupdate = select(select_condition, update_loss, zeros_like(update))

        return dx, zeros_like(indices), dupdate

    return bprop


@bprop_getters.register(P.ExtractVolumePatches)
def get_bprop_extract_volume_patches(self):
    """Generate bprop for ExtractVolumePatches"""
    extract_volume_patches = P.ExtractVolumePatches(ksizes=self.ksizes, strides=self.strides, padding=self.padding)
    concat = P.Concat(axis=-1)
    expend_dims = P.ExpandDims()
    scatter_nd = P.ScatterNd()
    slice_op = P.Slice()
    fill = P.Fill()
    dtype = P.DType()
    cast = P.Cast()
    matmul = P.MatMul()
    _, _, ksize_d, ksize_h, ksize_w = self.ksizes

    def bprop(x, out, dout):
        x_shape = P.Shape()(x)
        x_n, x_c, x_d, x_h, x_w = x_shape
        x_indices_num = 1 + x_d * x_h * x_w
        x_idx = cast(F.tuple_to_array(range(1, x_indices_num)), mstype.float16)
        x_idx = P.Reshape()(x_idx, (1, 1, x_d, x_h, x_w))
        x_idx_patched = extract_volume_patches(x_idx)
        x_idx_patched = cast(x_idx_patched, mstype.int32)
        out_shape = P.Shape()(out)
        _, _, out_planes, out_rows, out_cols = out_shape
        out_indices_num = out_planes * out_rows * out_cols * ksize_d * ksize_h * ksize_w
        out_idx = F.tuple_to_array(range(out_indices_num))
        out_idx = P.Reshape()(out_idx, (1, ksize_d * ksize_h * ksize_w, out_planes, out_rows, out_cols))
        idx_tensor = concat((expend_dims(x_idx_patched, -1), expend_dims(out_idx, -1)))
        idx_map = P.Reshape()(idx_tensor, (-1, 2))
        sp_shape = (x_indices_num, out_indices_num)
        sp_mat_full = scatter_nd(idx_map, fill(dtype(dout), (out_indices_num,), 1), sp_shape)
        sp_tensor = slice_op(sp_mat_full, (1, 0), (x_indices_num - 1, out_indices_num))
        grad_expended = P.Transpose()(P.Reshape()(dout, (x_n, x_c, out_planes, out_rows, out_cols,
                                                         ksize_d, ksize_h, ksize_w)), (2, 3, 4, 5, 6, 7, 0, 1))
        grad_flat = P.Reshape()(grad_expended, (-1, x_n * x_c))
        jac = matmul(sp_tensor, grad_flat)
        dx = P.Reshape()(jac, (x_d, x_h, x_w, x_n, x_c))
        dx = P.Transpose()(dx, (3, 4, 0, 1, 2))
        return (dx,)

    return bprop
