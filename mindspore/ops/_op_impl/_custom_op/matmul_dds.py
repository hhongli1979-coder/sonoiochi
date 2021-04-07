import numpy as np
from mindspore import Tensor
from mindspore.ops import prim_attr_register, PrimitiveWithInfer
from src.matmul_dds_grad import CusMatmulDDSGrad
from mindspore.ops import operations as P


class CusMatmulDDS(PrimitiveWithInfer):
    """MatmulDDS definition"""

    @prim_attr_register
    def __init__(self, bs, heads):
        """init MatmulDDS"""
        self.init_prim_io_names(inputs=['q', 'k', 'local_mask', 'global_mask'],
                                outputs=['local_prob', 'global_prob'])
        # self.matmul_dds_grad = CusMatmulDDSGrad()
        from src.matmul_dds_impl import CusMatmulDDSImpl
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
        l_size = (bs, heads, block_num, block_size // 16, block_size // 16, 16, 16)
        g_size = (bs, heads, block_num, global_size // 16, block_size // 16, 16, 16)

        return l_size, g_size

    def infer_dtype(self, q, k, local_mask, global_mask):
        return q, q

    def get_bprop(self):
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

