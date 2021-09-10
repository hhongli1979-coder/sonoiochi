import numpy as np
import pytest
from matmul_dds import CusMatmulDDS

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import composite as C
import mindspore.ops as ops

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class Net(nn.Cell):
    """Net definition"""

    def __init__(self, bs, heads):
        super(Net, self).__init__()
        self.matmul_dds = CusMatmulDDS(bs, heads)

    def construct(self, q, k, lm, gm,):
        lc, gc = self.matmul_dds(q, k, lm, gm)
        return lc, gc



def test_net():
    np.random.seed(0)
    bs = 2   # batch size
    heads = 8
    seq_len = 1024  # this op is designed for seq_len = 1024
    size_per_head = 64  # maximum size per head value is 128

    block_size = 64  # block size is designed to be 64
    block_num = seq_len // block_size
    global_size = seq_len // 4

    q_test_b1_h1 = np.random.rand(bs, seq_len, heads * size_per_head)
    q_test_b1_h1 = q_test_b1_h1 / 10.0
    q_test_b1_h1_zN = q_test_b1_h1.reshape((bs * seq_len // 16, 16, heads * size_per_head // 16, 16))
    q_test_b1_h1_zN = np.transpose(q_test_b1_h1_zN, (2, 0, 1, 3))
    q = q_test_b1_h1_zN.astype(np.float16)   # 为Q做分形

    k_test_b1_h1 = np.random.rand(bs, seq_len, heads * size_per_head)
    k_test_b1_h1 = k_test_b1_h1 / 10.0
    k_test_b1_h1_nZ = k_test_b1_h1.reshape((bs * seq_len // 16, 16, heads * size_per_head // 16, 16))
    k_test_b1_h1_nZ = np.transpose(k_test_b1_h1_nZ, (2, 0, 1, 3))
    k = k_test_b1_h1_nZ.astype(np.float16)  # 为K做分形

    local_mask_original = np.tril(np.ones((bs * block_num, block_size, block_size), dtype=np.float16))
    local_mask_original = -10000 * (1 - local_mask_original)
    local_mask_original = local_mask_original.reshape((bs, block_num, block_size, block_size))
    local_mask_original = np.transpose(local_mask_original, (0, 2, 1, 3))
    local_mask_original = local_mask_original.reshape((bs * block_size, block_num * block_size))
    local_mask_fx = local_mask_original.reshape((bs * block_size // 16, 16, block_num * block_size // 16, 16))
    local_mask = np.transpose(local_mask_fx, (2, 0, 1, 3))
    local_mask = local_mask.astype(np.float32)  # 生成local mask, 为local mask做分形

    global_mask_original = np.ones((seq_len, global_size), dtype=np.float16)
    for i in range(seq_len):
        for j in range(global_size):
            if i // 16 >= (j // 16 + 1) * 4:
                global_mask_original[i, j] = 0

    global_mask_original = -10000 * global_mask_original
    global_mask_fx = global_mask_original.reshape((seq_len // 16, 16, global_size // 16, 16))
    global_mask = np.transpose(global_mask_fx, (2, 0, 1, 3))
    global_mask = np.repeat(global_mask[np.newaxis, :, :, :, :, ], bs, axis=0)
    global_mask = global_mask.reshape((bs * global_size // 16, seq_len // 16, 16, 16))
    global_mask = global_mask.astype(np.float32)   # 生成global mask, 为global mask做分形
    # np.save('real_mask.npy', global_mask)

    local_prob_test_b1_h1_grad = np.random.rand(bs, heads, block_num, block_size, block_size)
    local_prob_test_b1_h1_grad = local_prob_test_b1_h1_grad / 10.0
    local_prob_test_b1_h1_grad_zN = local_prob_test_b1_h1_grad.reshape(
        (bs, heads, block_num, block_size // 16, 16, block_size // 16, 16))
    local_prob_test_b1_h1_grad_zN = np.transpose(local_prob_test_b1_h1_grad_zN, (0, 1, 2, 5, 3, 4, 6))
    local_prob_grad = local_prob_test_b1_h1_grad_zN.astype(np.float16)

    global_prob_test_b1_h1_grad = np.random.rand(bs, heads, block_num, block_size, global_size)
    global_prob_test_b1_h1_grad = global_prob_test_b1_h1_grad / 10.0
    global_prob_test_b1_h1_grad_zN = global_prob_test_b1_h1_grad.reshape(
        (bs, heads, block_num, block_size // 16, 16, global_size // 16, 16))
    global_prob_test_b1_h1_grad_zN = np.transpose(global_prob_test_b1_h1_grad_zN, (0, 1, 2, 5, 3, 4, 6))
    global_prob_grad = global_prob_test_b1_h1_grad_zN.astype(np.float16)

    matmul_dds = Net(bs, heads)  # 初始化算子
    # grad = ops.GradOperation(get_all=True)
    #
    # dq, dk = grad(matmul_dds)(Tensor(q), Tensor(k), Tensor(local_mask), Tensor(global_mask))  # 后向使用用例
    #
    # print("dq output: ", dq[0, 0])
    # print("dk output: ", dk[0, 0])
    # dq_np = dq.asnumpy()
    # dk_np = dk.asnumpy()
    #
    # np.save('dq_tik.npy', dq_np)
    # np.save('dk_tik.npy', dk_np)

    lc, gc = matmul_dds(Tensor(q), Tensor(k), Tensor(local_mask), Tensor(global_mask))  # 前向使用用例
    lc_np = lc.asnumpy()
    gc_np = gc.asnumpy()
    np.save('lc_out.npy', lc_np)
    np.save('gc_out.npy', gc_np)
    print("local output: ", lc_np[0, 0, 0, 0, 0])
    print("global output: ", gc_np[0, 0, 0, 0, 0])  # 输出为分型好的五维矩阵

