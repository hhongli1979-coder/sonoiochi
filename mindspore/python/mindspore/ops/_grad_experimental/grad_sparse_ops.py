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
from .. import functional as F
from .. import operations as P
from ..composite.multitype_ops.zeros_like_impl import zeros_like
from .._grad.grad_base import bprop_getters


@bprop_getters.register(P.SparseAddmm)
def get_bprop_sparse_addmm(self):
    """Generate bprop for SparseAddmm"""
    def bprop(indices, values, dense_shape, dense, dense_x2, alpha, beta, out, dout):
        return zeros_like(indices), zeros_like(values), zeros_like(dense_shape), zeros_like(dense), zeros_like(dense_x2), zeros_like(alpha), zeros_like(beta)
    return bprop
