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

"""Define the grad rules of sparse related operations."""
from .. import operations as P
from ..operations import _grad_ops as G
from .grad_base import bprop_getters


@bprop_getters.register(P.SparseAdd)
def get_bprop_sparse_add(self):
    """Grad definition for `SparseAdd` operation."""
    input_grad = G.SparseAddGrad()
    zeros_like = P.ZerosLike()

    def bprop(x1_indices, x1_values, x1_shape, x2_indices, x2_values, x2_shape, thresh, out, dout):
        dx = input_grad(dout, x1_indices, x2_indices, out[0])
        return zeros_like(x1_indices), dx[0], zeros_like(x1_shape), zeros_like(x2_indices), \
        dx[1], zeros_like(x2_shape), zeros_like(thresh)

    return bprop
