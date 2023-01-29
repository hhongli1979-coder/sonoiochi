# Copyright 2023 Huawei Technologies Co., Ltd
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
"""
Note: Attention Optimizers utilities
"""
from __future__ import absolute_import
from __future__ import division

import math
from mindspore.ops import operations as P
from mindspore.nn.cell import Cell


class _ScaledDotProduct(Cell):
    """
    This is an internal idegenerated implementation of scaled dot product which is being used by DiagonalReinforcement
    optimization (see ....)
    """
    def __init__(self, in_features, data_parallel=4):
        super(_ScaledDotProduct, self).__init__()
        self.sqrt_d = math.sqrt(in_features)
        self.matmul = P.BatchMatMul().shard(((data_parallel, 1, 1), (data_parallel, 1, 1)))
        self.matmul_trans_b = P.BatchMatMul(transpose_b=True).shard(((data_parallel, 1, 1), (data_parallel, 1, 1)))
        self.softmax = P.Softmax(axis=-1)

    def construct(self, q, k, v, mask):
        q = q / self.sqrt_d
        attn = self.matmul_trans_b(q, k)
        attn = self.softmax(attn)
        output = self.matmul(attn, v)
        return output


class DiagonalReinforcement(Cell):
    """
    This is an extension of the Linear Log Normal attention optimization.
    It calculates softmax on iblocks of data on the diagonal
    """
    def __init__(self, in_features):
        super(DiagonalReinforcement, self).__init__()
        self.reshape = P.Reshape()
        self.scaled_dot_product = _ScaledDotProduct(in_features)
        self.concat = P.Concat(axis=-2)
        self.transpose = P.Transpose()


    def construct(self, q, k, v, mask=None):
        k = self.transpose(k, (0, 1, 3, 2))
        b, h, n, d = F.shape(q)
        nd = d * (n // d)
        h_ext = h * (nd // d)
        if h_ext > 0:
            q_head = self.reshape(q[:, :, :nd, :], (b, h_ext, d, d))
            k_head = self.reshape(k[:, :, :nd, :], (b, h_ext, d, d))
            v_head = self.reshape(v[:, :, :nd, :], (b, h_ext, d, d))

            sdp = self.scaled_dot_product(q_head, k_head, v_head, mask)
            attn_out = self.reshape(sdp, (b, h, nd, d))
            if nd < n:
                attn_out_rem = self.scaled_dot_product(q[:, :, nd:, :], k[:, :, nd:, :], v[:, :, nd:, :], mask)
                attn_out = self.concat((attn_out, attn_out_rem))
        else:
            attn_out = self.scaled_dot_product(q, k, v, mask)
        return attn_out
