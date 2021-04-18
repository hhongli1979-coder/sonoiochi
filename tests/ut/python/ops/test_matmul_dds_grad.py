import numpy as np
import pytest
from matmul_dds_grad import CusMatmulDDSGrad

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import composite as C

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class Net(nn.Cell):
    """Net definition"""

    def __init__(self):
        super(Net, self).__init__()
        self.matmul_dds_grad = CusMatmulDDSGrad()

    def construct(self, q, k, local_prob, global_prob, local_prob_grad, global_prob_grad):
        dq, dk = self.matmul_dds_grad(q, k, local_prob, global_prob, local_prob_grad, global_prob_grad)
        return dq, dk


def matmul_dds_grad(q, k, local_prob, global_prob, local_prob_grad, global_prob_grad):
    # q bs, seq_len, heads*size_per_head
    # k bs, seq_len, heads*size_per_head
    # local_prob bs, heads, seq_len, block_size
    # global_prob bs, heads, seq_len, global_size
    # local_prob_grad bs, heads, seq_len, block_size
    # global_prob_grad bs, heads, seq_len, global_size

    new_q_shape = (bs, seq_len, heads, size_per_head)

    k = k.reshape(new_q_shape)
    k = k.transpose((0, 2, 3, 1))  # (bs, heads, seq_len, size_per_head)
    # k = k.transpose((0, 1, 3, 2))
    # grad_x = grad_softmax * softmax - sum(grad_softmax * softmax) * softmax
    prob = np.concatenate((local_prob, global_prob), axis=-1)  # prob bs, heads, seq_len, block_size+global_size
    prob_grad = np.concatenate((local_prob_grad, global_prob_grad),
                               axis=-1)  # prob_grad bs, heads, seq_len, block_size+global_size
    d_prob = prob * prob_grad  # grad_softmax * softmax
    d_prob_sum = np.sum(d_prob, axis=-1)  # sum(grad_softmax * softmax)

    d_prob_sum = d_prob_sum.reshape((bs, heads, seq_len, 1))
    #     d_prob_sum = 2
    d_prob_2 = d_prob_sum * prob  # sum(grad_softmax * softmax) * softmax
    # print(d_prob_sum.shape)
    ds = d_prob - d_prob_2  # grad_softmax * softmax - sum(grad_softmax * softmax) * softmax

    local_ds = ds[:, :, :, 0:64]  # bs, heads, seq_len, block_size
    global_ds = ds[:, :, :, 64:]  # bs, heads, seq_len, global_size
    # print(local_ds[0, 0, 0:16, 48:64])

    # global dq calculation
    # dw X K.T
    global_k = np.ones((bs, heads, size_per_head, 256))  # bs, heads, size_per_head, global_size
    for b in range(bs):
        for head in range(heads):
            global_idx = 3 - head % 4
            for block in range(block_num):
                global_k[b, head, :, 16 * block:16 * block + 16] = k[b, head, :,
                                                                   64 * block + 16 * global_idx:64 * block + 16 * global_idx + 16]

    global_k = global_k.transpose((0, 1, 3, 2))  # bs, heads, global_size, size_per_head

    dq_global = np.matmul(global_ds, global_k)  # bs, heads, seq_len, size_per_head

    # local dq calculation
    k_local = k.reshape((bs, heads, size_per_head, block_num, block_size))
    k_local = k_local.transpose((0, 1, 3, 2, 4))  # bs, heads, block_num, size_per_head, block_size
    k_local = k_local.transpose((0, 1, 2, 4, 3))  # bs, heads, block_num, block_size, size_per_head
    # local_ds (bs, heads, seq_len, block_size)
    local_ds_shape = (bs, heads, block_num, block_size, block_size)
    local_ds = local_ds.reshape(local_ds_shape)
    local_dq = np.matmul(local_ds, k_local)  # bs, heads, block_num, block_size, size_per_head
    # print(k_local[0, 0, 0, 0:16, 16:32])
    dq_shape = (bs, heads, seq_len, size_per_head)  # bs, heads, seq_len, size_per_head

    local_dq = local_dq.reshape(dq_shape)  # bs, heads, seq_len, size_per_head

    dq = dq_global + local_dq  # bs, heads, seq_len, size_per_head

    # dk calculation q.T X dw
    # global dk calculation
    q = q.reshape(new_q_shape)
    q = q.transpose((0, 2, 3, 1))  # bs, heads, size_per_head, seq_len
    dk_global = np.matmul(q, global_ds)  # bs, heads, size_per_head, global_size

    # local dk calculation
    q_local = q.reshape((bs, heads, size_per_head, block_num, block_size))
    q_local = q_local.transpose((0, 1, 3, 2, 4))  # bs, heads, block_num, size_per_head, block_size
    dk_local = np.matmul(q_local, local_ds)  # bs, heads, block_num, size_per_head, block_size

    dk_local = dk_local.transpose((0, 1, 3, 2, 4))  # bs, heads, size_per_head, block_num, block_size
    dk_shape = (bs, heads, size_per_head, seq_len)  # bs, heads, size_per_head, seq_len
    dk_local = dk_local.reshape(dk_shape)  # bs, heads, size_per_head, seq_len

    # dk caculation
    for b in range(bs):
        for head in range(heads):
            global_idx = 3 - head % 4
            for block in range(block_num):
                dk_local[b, head, :, 64 * block + 16 * global_idx:64 * block + 16 * global_idx + 16] += dk_global[b,
                                                                                                        head, :,
                                                                                                        16 * block:16 * block + 16]

    return dq, dk_local


def test_net():
    np.random.seed(2)
    bs = 2
    heads = 4
    seq_len = 1024
    size_per_head = 128
    block_size = 64
    block_num = seq_len // block_size
    global_size = seq_len // 4

    q_test_b1_h1 = np.random.rand(bs, seq_len, heads * size_per_head)
    q_test_b1_h1 = q_test_b1_h1 / 10.0
    np.save('q_test_b1_h1.npy', q_test_b1_h1)
    q_test_b1_h1_zN = q_test_b1_h1.reshape((bs * seq_len // 16, 16, heads * size_per_head // 16, 16))
    q_test_b1_h1_zN = np.transpose(q_test_b1_h1_zN, (2, 0, 1, 3))
    q = q_test_b1_h1_zN.astype(np.float16)

    k_test_b1_h1 = np.random.rand(bs, seq_len, heads * size_per_head)
    k_test_b1_h1 = k_test_b1_h1 / 10.0
    np.save('k_test_b1_h1.npy', k_test_b1_h1)
    k_test_b1_h1_nZ = k_test_b1_h1.reshape((bs * seq_len // 16, 16, heads * size_per_head // 16, 16))
    k_test_b1_h1_nZ = np.transpose(k_test_b1_h1_nZ, (2, 0, 1, 3))
    k = k_test_b1_h1_nZ.astype(np.float16)

    local_prob_test_b1_h1 = np.random.rand(bs, heads, block_num, block_size, block_size)
    local_prob_test_b1_h1 = local_prob_test_b1_h1 / 10.0
    np.save('local_prob_test_b1_h1.npy', local_prob_test_b1_h1)
    local_prob_test_b1_h1_zN = local_prob_test_b1_h1.reshape(
        (bs, heads, block_num, block_size // 16, 16, block_size // 16, 16))
    local_prob_test_b1_h1_zN = np.transpose(local_prob_test_b1_h1_zN, (0, 1, 2, 5, 3, 4, 6))
    np.save('local_prob_test_b1_h1_zN.npy', local_prob_test_b1_h1_zN)
    local_prob = local_prob_test_b1_h1_zN.astype(np.float16)

    global_prob_test_b1_h1 = np.random.rand(bs, heads, block_num, block_size, global_size)
    global_prob_test_b1_h1 = global_prob_test_b1_h1 / 10.0
    np.save('global_prob_test_b1_h1.npy', global_prob_test_b1_h1)
    global_prob_test_b1_h1_zN = global_prob_test_b1_h1.reshape(
        (bs, heads, block_num, block_size // 16, 16, global_size // 16, 16))
    global_prob_test_b1_h1_zN = np.transpose(global_prob_test_b1_h1_zN, (0, 1, 2, 5, 3, 4, 6))
    np.save('global_prob_test_b1_h1_zN.npy', global_prob_test_b1_h1_zN)
    global_prob = global_prob_test_b1_h1_zN.astype(np.float16)

    local_prob_test_b1_h1_grad = np.random.rand(bs, heads, block_num, block_size, block_size)
    local_prob_test_b1_h1_grad = local_prob_test_b1_h1_grad / 10.0
    np.save('local_prob_test_b1_h1_grad.npy', local_prob_test_b1_h1_grad)
    local_prob_test_b1_h1_grad_zN = local_prob_test_b1_h1_grad.reshape(
        (bs, heads, block_num, block_size // 16, 16, block_size // 16, 16))
    local_prob_test_b1_h1_grad_zN = np.transpose(local_prob_test_b1_h1_grad_zN, (0, 1, 2, 5, 3, 4, 6))
    np.save('local_prob_test_b1_h1_grad_zN.npy', local_prob_test_b1_h1_grad_zN)
    local_prob_grad = local_prob_test_b1_h1_grad_zN.astype(np.float16)

    global_prob_test_b1_h1_grad = np.random.rand(bs, heads, block_num, block_size, global_size)
    global_prob_test_b1_h1_grad = global_prob_test_b1_h1_grad / 10.0
    np.save('global_prob_test_b1_h1_grad.npy', global_prob_test_b1_h1_grad)
    global_prob_test_b1_h1_grad_zN = global_prob_test_b1_h1_grad.reshape(
        (bs, heads, block_num, block_size // 16, 16, global_size // 16, 16))
    global_prob_test_b1_h1_grad_zN = np.transpose(global_prob_test_b1_h1_grad_zN, (0, 1, 2, 5, 3, 4, 6))
    np.save('global_prob_test_b1_h1_grad_zN.npy', global_prob_test_b1_h1_grad_zN)
    global_prob_grad = global_prob_test_b1_h1_grad_zN.astype(np.float16)

    # real_dq, real_dk = matmul_dds_grad(q_test_b1_h1, k_test_b1_h1, local_prob_test_b1_h1, global_prob_test_b1_h1,
    #                                    local_prob_test_b1_h1_grad, global_prob_test_b1_h1_grad)


    matmul_dds_grad = Net()
    dq, dk = matmul_dds_grad(Tensor(q), Tensor(k), Tensor(local_prob), Tensor(global_prob),
                             Tensor(local_prob), Tensor(global_prob))
    dq_np = dq.asnumpy()
    dk_np = dk.asnumpy()
    np.save('lc_out.npy', dq_np)
    np.save('gc_out.npy', dk_np)
    print("local output: ", dq[0, 0])
    print("global output: ", dk[0, 0])
