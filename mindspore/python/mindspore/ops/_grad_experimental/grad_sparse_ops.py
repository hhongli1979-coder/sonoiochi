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
from ...common import dtype as mstype
from .. import functional as F
from .. import operations as P
from ..operations import _csr_ops
from ..composite.multitype_ops.zeros_like_impl import zeros_like
from ..composite.multitype_ops._constexpr_utils import infer_out_shape
from .grad_base import bprops, bprop_getters



@bprop_getters.register(P.SparseAddmm)
def get_bprop_sparse_addmm(self):
    """Generate bprop for SparseTensorDenseMatmul"""
    sparse_addmm = P.SparseAddmm()

    def bprop(indices, values, dense_shape, dense_x1, dense_x2, alpha, beta, out, dout):
        dense_grad = sparse_addmm(indices, values, dense_shape, dout, dense_x2, alpha, beta)
        perm = (1, 0)
        dense_grad = F.transpose(dense_grad, perm)
        rows = indices[:, 0]
        cols = indices[:, 1]
        parts_a = F.gather(dout, rows, 0)
        parts_b = F.gather(F.transpose(dense_x1, perm), cols, 0)
        values_grad = F.reduce_sum(parts_a * parts_b, 1)
        return zeros_like(indices), values_grad * alpha, zeros_like(dense_shape), dense_grad
    return bprop

