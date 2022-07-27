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
from ...common import dtype as mstype
from .. import functional as F
from .. import operations as P
from mindspore.ops.operations import _grad_ops as G
from ..operations import _csr_ops
from ..composite.multitype_ops.zeros_like_impl import zeros_like
from ..composite.multitype_ops._constexpr_utils import infer_out_shape
from .grad_base import bprops, bprop_getters


@bprop_getters.register(P.SparseSlice)
def get_bprop_sparse_slice(self):
    """Grad definition for `SparseSlice` operation."""
    sparse_slice_grad = G.SparseSliceGrad()
    zeros_like = P.ZerosLike()

    def bprop(indices, values, shape, start, size, out, dout):
        grad_op = sparse_slice_grad(dout[1], indices, start, out[0])
        return zeros_like(indices), grad_op, zeros_like(shape), zeros_like(start), zeros_like(size)
    
    return bprop