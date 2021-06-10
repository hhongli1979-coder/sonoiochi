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
"""dense*sparse to dense ops"""
import mindspore.context as context
from mindspore.ops import PrimitiveWithInfer, prim_attr_register

__all__ = ["DSDMatmul",
           "DSDGrad",
           "CusMatmulDDS",
           "CusMatmulDDSGrad"]


class DSDMatmul(PrimitiveWithInfer):
    """
    The definition of the CusSquare primitive.
    """
    @prim_attr_register
    def __init__(self):
        self.init_prim_io_names(
            inputs=['input_w1', 'input_w2', 'input_v'], outputs=['output_y'])
        self.is_ascend = context.get_context('device_target') == "Ascend"
        if self.is_ascend:
            # Import the entry function of the kernel implementation from relative path or PYTHONPATH.
            # pylint: disable=unused-import
            from mindspore.ops._op_impl._custom_op.dsd_impl import \
                DSDMatmulimpl

    def infer_shape(self, input_w1_shape, input_w2_shape, input_v_shape):
        batch_size = input_w1_shape[0]
        head = input_w1_shape[1]
        # block_num = input_w1_shape[2]
        # block_size = input_w1_shape[4] * 16
        # head_size = input_w1_shape[3] * 16
        # global_size = input_w2_shape[3] * 16
        v_embedding = input_v_shape[1] * 16 // head
        seq_len = input_v_shape[0] * 16 // batch_size
        return (batch_size, head, v_embedding // 16, seq_len//16, 16, 16)

    def infer_dtype(self, data_dtype1, data_dtype2, data_dtype3):
        return data_dtype1

    def get_bprop(self):
        def bprop(w1_gm, w2_gm, v_gm, out, dout):
            # w1_gm, w2_gm, v_gm = data
            d_w1_gm, d_w2_gm, d_v_gm = DSDGrad()(w1_gm, w2_gm, v_gm, out, dout)
            return d_w1_gm, d_w2_gm, d_v_gm
        return bprop


class DSDGrad(PrimitiveWithInfer):
    """
    The definition of the CusSquare primitive.
    """
    @prim_attr_register
    def __init__(self):
        self.init_prim_io_names(inputs=['w1_gm', 'w2_gm', 'v_gm', 'a_gm', 'd_a_gm'],
                                outputs=['d_w1_gm', 'd_w2_gm', 'd_v_gm'])
        # self.add_prim_attr('_custom_op_flag', True)
        # Import the entry function of the kernel implementation from relative path or PYTHONPATH.
        # pylint: disable=unused-import
        from mindspore.ops._op_impl._custom_op.dsd_back_impl import \
            dsdbpropimpl

    def infer_shape(self, input_w1_shape, input_w2_shape, input_v_shape, input_a_shape, input_da_shape):
        return input_w1_shape, input_w2_shape, input_v_shape

    def infer_dtype(self, data_dtype1, data_dtype2, data_dtype3, data_dtype4, data_dtype5):
        return data_dtype1, data_dtype1, data_dtype1


class CusMatmulDDS(PrimitiveWithInfer):
    """MatmulDDS definition"""

    @prim_attr_register
    def __init__(self, bs, heads):
        """init MatmulDDS"""
        self.init_prim_io_names(inputs=['q', 'k', 'local_mask', 'global_mask'],
                                outputs=['local_prob', 'global_prob'])
        # self.matmul_dds_grad = CusMatmulDDSGrad()
        # pylint: disable=unused-import
        from mindspore.ops._op_impl._custom_op.matmul_dds_impl import \
            CusMatmulDDSImpl
        self.heads = heads

    def infer_shape(self, q, k, local_mask, global_mask):
        seq_len = local_mask[0] * local_mask[-1]
        bs = q[1] * q[2] // seq_len
        global_size = seq_len // 4
        size_per_head = q[0] * q[-1] // self.heads
        heads = q[0] * q[-1] // size_per_head
        # size_per_head = k[0] * k[-1] // heads
        block_size = local_mask[1] * local_mask[2] // bs
        block_num = seq_len // block_size
        l_size = (bs, heads, block_num, block_size //
                  16, block_size // 16, 16, 16)
        g_size = (bs, heads, block_num, global_size //
                  16, block_size // 16, 16, 16)

        return l_size, g_size

    def infer_dtype(self, q, k, local_mask, global_mask):
        return q, q

    def get_bprop(self):
        """back propagation of dds"""
        def bprop(q, k, local_mask, global_mask, out, d_out):
            lc, gc = out
            d_lc, d_gc = d_out
            dq, dk = CusMatmulDDSGrad()(q, k, lc, gc, d_lc, d_gc)
            dk = P.Transpose()(dk, (1, 0, 3, 2))
            # local_mask = 0
            # d_local_mask = local_mask
            # global_mask = 0
            # d_global_mask = global_mask
            all_d = (dq, dk, None, None)
            return all_d
        return bprop


class CusMatmulDDSGrad(PrimitiveWithInfer):
    """MatmulDDS definition"""

    @prim_attr_register
    def __init__(self):
        """init MatmulDDS"""
        self.init_prim_io_names(inputs=['q', 'k', 'local_prob', 'global_prob', 'local_prob_grad', 'global_prob_grad'],
                                outputs=['dq', 'dk'])
        # pylint: disable=unused-import
        from mindspore.ops._op_impl._custom_op.matmul_dds_grad_impl import \
            matmul_dds_grad

    def infer_shape(self, q, k, local_prob, global_prob, local_prob_grad, global_prob_grad):
        # local_size = local_prob[3]
        # global_size = global_prob[3]
        k_size = (q[1], q[0], q[3], q[2])

        return q, k_size

    def infer_dtype(self, q, k, local_prob, global_prob, local_prob_grad, global_prob_grad):
        return q, k
