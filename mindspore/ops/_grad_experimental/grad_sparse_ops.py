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

"""Define the grad rules of sparse tensor related operations."""

from mindspore.common import dtype as mstype
import numpy as np
from .. import functional as F
from .. import operations as P
from .._grad.grad_base import bprop_getters
from .._grad.grad_math_ops import binop_grad_common
from ..composite.multitype_ops.zeros_like_impl import zeros_like
from ..operations import _grad_ops as G
from ..primitive import constexpr

@bprop_getters.register(P.SparseSegmentMean)
def get_bprop_sparse_segment_mean(self):
    """Grad definition for `SparseSegmentMean` operation."""
    input_grad = G.SprarseSegmentMeanGrad()
    shape = P.Shape()

    def bprop(x, indices, segment_ids, out, dout):
        output_dim0 = shape(x)[0]
        dx = input_grad(dout[0], indices, segment_ids, output_dim0)
        return (dx,)

    return bprop