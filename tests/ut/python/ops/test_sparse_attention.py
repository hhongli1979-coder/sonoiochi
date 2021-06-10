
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
"""
test sparse attention
"""
import numpy as np
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.ops.operations._sparse_attention_ops import DSDMatmul, DSDGrad, CusMatmulDDS, CusMatmulDDSGrad

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class NetDSDBack(nn.Cell):
    def __init__(self):
        super(NetDSDBack, self).__init__()
        self.backward = DSDGrad()

    def construct(self, w1_gm, w2_gm, v_gm, a_gm, d_a_gm):
        return self.backward(w1_gm, w2_gm, v_gm, a_gm, d_a_gm)


def back_numpy1(bs, head, seq_len, block_size, block_num, head_size, global_size, v_embd, v, d_a,
                w_global, w_local):
    d_global = d_a
    d_local = d_a
    v = np.reshape(v, (bs, seq_len, head, v_embd))

    # d_w_local
    d_w_local = np.zeros((bs, head, seq_len, head_size))
    for b in range(bs):
        for h in range(head):
            for w_i in range(block_num):
                da_i = d_local[b, h, w_i*block_size:(w_i+1)*block_size, :]
                v_i_t = np.transpose(
                    v[b, w_i*block_size:(w_i+1)*block_size, h, :])
                d_w_local[b, h, w_i *
                          block_size:(w_i+1)*block_size, :] = da_i.dot(v_i_t)

    # d_w_global
    d_w_global = np.zeros((bs, head, seq_len, global_size))
    for b in range(bs):
        for h in range(head):
            global_idx = 3 - h % 4
            v_i = np.zeros((global_size, v_embd))
            for n in range(block_num):
                v_i[n*16:(n+1)*16, :] = v[b, n*block_size + global_idx *
                                          16: n*block_size + (1+global_idx)*16, h, :]
            v_i_t = np.transpose(v_i)  # v_ebd, global
            da_i = d_global[b, h, :, :]   # seq_len, vebd
            d_w_global[b, h, :, :] = da_i.dot(v_i_t)

    # d_v
    # d_v_global
    w_global = np.reshape(
        w_global, (bs, head, block_num*block_size, global_size))
    w_local = np.reshape(
        w_local, (bs, head, block_num * block_size, head_size))

    d_v_global = np.zeros((bs, head, global_size, v_embd))
    d_v = np.zeros((bs, head, seq_len, v_embd))
    for b in range(bs):
        for h in range(head):
            global_idx = 3 - h % 4

            w_global_i = np.transpose(
                w_global[b, h, :, :])  # globalsize*seqlen
            d_global_i = d_global[b, h, :, :]               # seq * vebd

            d_v_global[b, h, :, :] = w_global_i.dot(d_global_i)

            for w_i in range(block_num):
                # blocksize, vebd
                d_local_i = d_local[b, h,
                                    (block_size*w_i):((w_i+1)*block_size), :]
                w_local_i = np.transpose(
                    w_local[b, h, (block_size*w_i):((w_i+1)*block_size), :])  # headsize,blocksize
                d_v[b, h, (block_size * w_i):((w_i + 1) * block_size),
                    :] = w_local_i.dot(d_local_i)

                d_v[b, h, ((block_size * w_i) + (global_idx*16)):((block_size * w_i) + ((global_idx+1)*16)), :] = \
                    d_v[b, h, ((block_size * w_i) + (global_idx * 16)):((block_size * w_i) +
                                                                        ((global_idx + 1) * 16)), :] + \
                    d_v_global[b, h, (w_i*16):((w_i+1)*16)]

    return d_w_local, d_w_global, d_v


def test_net3():
    batch_size = 4
    head = 13
    block_num = 1024//64
    block_size = 64
    head_size = 64
    global_size = 256
    v_embedding = 128  # 128
    seq_len = 1024
    # 12
    # 21

    np.random.seed(77)
    v = np.random.random((batch_size * seq_len, head *
                          v_embedding)).astype(np.float16)
    d_a = np.random.random(
        (batch_size, head, seq_len, v_embedding)).astype(np.float16)
    # d_global = np.random.random((batch_size, head, seq_len, v_embedding)).astype(np.float16)
    w_global = np.random.random(
        (batch_size, head, block_num, block_size, global_size)).astype(np.float16)
    w_local = np.random.random(
        (batch_size, head, block_num, block_size, head_size)).astype(np.float16)

    d_w_local_np, d_w_global_np, d_v_np = back_numpy1(batch_size, head, seq_len, block_size, block_num,
                                                      head_size, global_size, v_embedding,
                                                      v, d_a, w_global, w_local)

    d_w_local_np = np.reshape(d_w_local_np, (batch_size, head, block_num,
                                             block_size//16, 16, head_size//16, 16)).transpose((0, 1, 2, 5, 3, 4, 6))

    # (batch_size, head, block_num, global_size // 16, head_size // 16, 16, 16)
    # (bs, head, seq_len, global_size)
    d_w_global_np = np.reshape(d_w_global_np, (batch_size, head, block_num,
                                               block_size//16, 16,
                                               global_size//16, 16)).transpose((0, 1, 2, 5, 3, 4, 6))
    #
    # # (batch_size, seq_len // 16, head, v_embedding // 16, 16, 16)
    # # (bs, head, seq_len, v_embd)
    d_v_np = np.reshape(d_v_np, (batch_size, head, seq_len//16, 16, v_embedding//16, 16)).transpose(
        (0, 2, 1, 4, 5, 3)).reshape((batch_size*seq_len//16, head*v_embedding//16, 16, 16))

    # v_gm = np.reshape(v, (batch_size, seq_len // 16, 16, head, v_embedding // 16, 16)).transpose((0,1,3,4,5,2))
    v_gm = np.reshape(v,
                      (batch_size*seq_len//16, 16, head*v_embedding//16, 16)).transpose((0, 2, 3, 1))
    d_a_gm = np.reshape(d_a, (batch_size, head, seq_len//16,
                              16, v_embedding//16, 16)).transpose((0, 1, 4, 2, 3, 5))
    # d_global_gm = np.reshape(d_global,
    # (batch_size, head, seq_len//16,16, v_embedding//16,16)).transpose((0,1,4,2,3,5))
    w1_gm = np.reshape(w_local, (batch_size, head, block_num, block_size //
                                 16, 16, head_size//16, 16)).transpose((0, 1, 2, 5, 3, 4, 6))
    w2_gm = np.reshape(w_global, (batch_size, head, block_num, block_size //
                                  16, 16, global_size//16, 16)).transpose((0, 1, 2, 5, 3, 4, 6))

    # # v:小n大z
    # v_gm = np.random.random((batch_size, seq_len // 16, head, v_embedding // 16, 16, 16)).astype(np.float16)
    #
    # 小z大n
    a_gm = np.random.random(
        (batch_size, head, v_embedding // 16, seq_len // 16, 16, 16)).astype(np.float16)

    print('w1_gm:', w1_gm.shape)
    print('w2_gm:', w2_gm.shape)
    print('v_gm:', v_gm.shape)
    print('a_gm:', a_gm.shape)
    print('d_a_gm:', d_a_gm.shape)
    net = NetDSDBack()
    d_w1_gm, d_w2_gm, d_v_gm = net(Tensor(w1_gm), Tensor(
        w2_gm), Tensor(v_gm), Tensor(a_gm), Tensor(d_a_gm))
    data1 = d_w1_gm.asnumpy()
    data2 = d_w2_gm.asnumpy()
    data3 = d_v_gm.asnumpy()

    delta_w1 = data1 - d_w_local_np
    delta_w2 = data2 - d_w_global_np
    delta_v = data3 - d_v_np
    print('#'*20)
    print(np.sum(np.abs(delta_w1/d_w_local_np) > 0.001))
    print(np.sum(np.abs(delta_w2/d_w_global_np) > 0.001))
    print(np.sum(np.abs(delta_v/d_v_np) > 0.001))
    # grad = ops.GradOperation(sens_param=True)
    # dw1,dw2,dv = grad(net)(Tensor(w1), Tensor(w2), Tensor(v))


class NetDSD(nn.Cell):
    def __init__(self):
        super(NetDSD, self).__init__()
        self.matmul = DSDMatmul()

    def construct(self, input_w1, input_w2, input_v):
        return self.matmul(input_w1, input_w2, input_v)


def back_numpy(bs, head, seq_len, block_size, block_num, head_size, global_size, v_embd, v, d_a,
               w_global, w_local):
    d_global = d_a
    d_local = d_a
    v = np.reshape(v, (bs, seq_len, head, v_embd))

    # d_w_local
    d_w_local = np.zeros((bs, head, seq_len, head_size))
    for b in range(bs):
        for h in range(head):
            for w_i in range(block_num):
                da_i = d_local[b, h, w_i*block_size:(w_i+1)*block_size, :]
                v_i_t = np.transpose(
                    v[b, w_i*block_size:(w_i+1)*block_size, h, :])
                d_w_local[b, h, w_i *
                          block_size:(w_i+1)*block_size, :] = da_i.dot(v_i_t)

    # w1_gm = np.random.random((bs, head, block_num, block_size, head_size))

    # d_w_global
    d_w_global = np.zeros((bs, head, seq_len, global_size))
    for b in range(bs):
        for h in range(head):
            global_idx = 3 - h % 4
            v_i = np.zeros((global_size, v_embd))
            for n in range(block_num):
                v_i[n*16:(n+1)*16, :] = v[b, n*block_size + global_idx *
                                          16: n*block_size + (1+global_idx)*16, h, :]
            v_i_t = np.transpose(v_i)  # v_ebd, global
            da_i = d_global[b, h, :, :]   # seq_len, vebd
            d_w_global[b, h, :, :] = da_i.dot(v_i_t)

    # d_v
    # d_v_global
    w_global = np.reshape(
        w_global, (bs, head, block_num*block_size, global_size))
    w_local = np.reshape(
        w_local, (bs, head, block_num * block_size, head_size))

    d_v_global = np.zeros((bs, head, global_size, v_embd))
    d_v = np.zeros((bs, head, seq_len, v_embd))
    for b in range(bs):
        for h in range(head):
            global_idx = 3 - h % 4

            w_global_i = np.transpose(
                w_global[b, h, :, :])  # globalsize*seqlen
            d_global_i = d_global[b, h, :, :]               # seq * vebd

            d_v_global[b, h, :, :] = w_global_i.dot(d_global_i)

            for w_i in range(block_num):
                # blocksize, vebd
                d_local_i = d_local[b, h,
                                    (block_size*w_i):((w_i+1)*block_size), :]
                w_local_i = np.transpose(
                    w_local[b, h, (block_size*w_i):((w_i+1)*block_size), :])  # headsize,blocksize
                d_v[b, h, (block_size * w_i):((w_i + 1) * block_size),
                    :] = w_local_i.dot(d_local_i)

                d_v[b, h, ((block_size * w_i) + (global_idx*16)):((block_size * w_i) + ((global_idx+1)*16)), :] = \
                    d_v[b, h, ((block_size * w_i) + (global_idx * 16)):((block_size * w_i) +
                                                                        ((global_idx + 1) * 16)), :] + \
                    d_v_global[b, h, (w_i*16):((w_i+1)*16)]

    return d_w_local, d_w_global, d_v


def test_net1():
    batch_size = 1
    head = 1
    block_num = 2048//64
    block_size = 64
    head_size = 64
    global_size = 512
    v_embedding = 128  # 128
    seq_len = 2048
    # 12
    # 21

    np.random.seed(77)
    w1 = np.random.random((batch_size, head, seq_len, block_size)).astype(
        np.float16)
    w2 = np.random.random((batch_size, head, seq_len, global_size)).astype(
        np.float16)
    v = np.random.random((batch_size * seq_len, head *
                          v_embedding)).astype(np.float16)
    d_a = np.random.random(
        (batch_size, head, seq_len, v_embedding)).astype(np.float16)
    # d_a = np.zeros((batch_size, head, seq_len, v_embedding)).astype(np.float16)

    # numpy
    v1 = np.reshape(v, (batch_size, seq_len, head, v_embedding))

    local_output = np.zeros((batch_size, head, seq_len, v_embedding))
    global_output = np.zeros(
        (batch_size, head, seq_len, v_embedding), dtype=np.float16)
    #
    for b in range(batch_size):
        for h in range(head):
            for n in range(block_num):
                w_i = w1[b, h, n * block_size:(n + 1) * block_size, :]
                v_i = v1[b, n * block_size:(n + 1) * block_size, h, :]
                local_output[b, h, n *
                             block_size:(n + 1) * block_size, :] = w_i.dot(v_i)

            global_idx = 3 - h % 4
            v_i = np.zeros((global_size, v_embedding))
            for n in range(block_num):
                v_i[n * 16:(n + 1) * 16, :] = \
                    v1[b,
                       n * block_size + global_idx * 16: n * block_size + (1 + global_idx) * 16,
                       h, :]

            global_output[b, h, :, :] = w2[b, h, :, :].dot(v_i)

    # (batch_size, head, v_embedding // 16, seq_len//16, 16, 16)
    # output_numpy = local_output + global_output
    # output_numpy = output_numpy.reshape((batch_size, head, seq_len // 16,
    # 16, v_embedding // 16, 16)).transpose((0, 1, 4, 2, 3, 5))

    w_local = np.reshape(
        w1, (batch_size, head, block_num, block_size, head_size))
    w_global = np.reshape(
        w2, (batch_size, head, block_num, block_size, global_size))

    d_w_local_np, d_w_global_np, d_v_np = back_numpy(batch_size, head, seq_len, block_size,
                                                     block_num, head_size, global_size, v_embedding,
                                                     v, d_a, w_global, w_local)

    d_w_local_np = np.reshape(d_w_local_np, (batch_size, head, block_num,
                                             block_size//16, 16, head_size//16, 16)).transpose((0, 1, 2, 5, 3, 4, 6))

    # (batch_size, head, block_num, global_size // 16, head_size // 16, 16, 16)
    # (bs, head, seq_len, global_size)
    d_w_global_np = np.reshape(d_w_global_np, (batch_size, head, block_num,
                                               block_size//16, 16,
                                               global_size//16, 16)).transpose((0, 1, 2, 5, 3, 4, 6))

    # (batch_size, seq_len // 16, head, v_embedding // 16, 16, 16)
    # (bs, head, seq_len, v_embd)
    d_v_np = np.reshape(d_v_np, (batch_size, head, seq_len//16, 16, v_embedding//16, 16)).transpose(
        (0, 2, 1, 4, 5, 3)).reshape((batch_size*seq_len//16, head*v_embedding//16, 16, 16))

    w1 = np.reshape(w1,
                    (batch_size, head, block_num,
                     block_size//16, 16, head_size//16, 16)).transpose((0, 1, 2, 5, 3, 4, 6))
    w2 = np.reshape(w2,
                    (batch_size, head, block_num,
                     head_size//16, 16, global_size//16, 16)).transpose((0, 1, 2, 5, 3, 4, 6))
    v = np.reshape(v,
                   (batch_size*seq_len//16, 16, head*v_embedding//16, 16)).transpose((0, 2, 3, 1))
    d_a_gm = np.reshape(d_a, (batch_size, head, seq_len // 16,
                              16, v_embedding // 16, 16)).transpose((0, 1, 4, 2, 3, 5))
    # w1 = np.random.random((1, 2, 16, 4, 4, 16, 16)).astype(np.float16)
    # w2 = np.random.random((1, 2, 16, 16, 4, 16, 16)).astype(np.float16)
    # v = np.random.random((64, 16, 16, 16)).astype(np.float16)
    # print(w1)
    # print('w1:',w1.shape)
    # print('w2:',w2.shape)
    # print('v:',v.shape)
    net = NetDSD()
    # output = net(Tensor(w1), Tensor(w2), Tensor(v))
    # output = output.asnumpy()
    grad = ops.GradOperation(sens_param=True, get_all=True)

    dw1, dw2, dv = grad(net)(Tensor(w1), Tensor(w2), Tensor(v), Tensor(d_a_gm))
    # dw1 = dw1.numpy()
    # dw2 = dw2.numpy()
    # dv = dv.numpy()

    print('!!!!')
    print(d_w_local_np.shape)
    print(dw1.shape)
    print('!!!!')
    print(d_w_global_np.shape)
    print(dw2.shape)
    print('!!!!')
    print(d_v_np.shape)
    print(dv.shape)

    # delta1 = d_w_local_np-dw1
    # delta2 = d_w_global_np-dw2
    # delta3 = d_v_np-dv
    print('!!!')
    print(d_w_local_np[-1, -1, -1, -1, -1, :, :])
    print(dw1[-1, -1, -1, -1, -1, :, :])
    print('@@@')
    print(d_w_global_np[-1, -1, -1, -1, -1, :, :])
    print(dw2[-1, -1, -1, -1, -1, :, :])
    print('$$$')
    print(d_v_np[-1, -1, :, :])
    print(dv[-1, -1, :, :])

    print(np.sum(np.abs((d_w_local_np - dw1.asnumpy()) / d_w_local_np) > 0.001))
    print(np.sum(np.abs((d_w_global_np-dw2.asnumpy()) / d_w_global_np) > 0.001))
    print(np.sum(np.abs((d_v_np-dv.asnumpy()) / d_v_np) > 0.001))

    # grad = ops.GradOperation(get_all=True)
    # dw1, dw2, dv = grad(net)(Tensor(w1), Tensor(w2), Tensor(v))
    #
    # print('@@@@w2')
    # print(dw1[0,0,0,0,0,:,:])
    # print('@@@@w2')
    # print(dw2[0,0,0,0,0,:,:])
    # print('@@@@dv')
    # print(dv[0,0,:,:])

    # print(len(output))
    # print(output.shape)
    # output = output.numpy()
    # print('@@@@')
    # print(np.sum(np.abs(output-w1 / output) > 0.001))
    # dw1, dw2, dv
    # dw1 = dw1.numpy()
    # dw2 = dw2.numpy()
    # dv = dv.numpy()
    #
    # print(np.sum(np.abs(delta/output_numpy)>0.001))
    # print('@@@@@@@@')
    # print(output)
    # print('########')
    # print(output_numpy)
    # delta = output-output_numpy
    # print('@@@@@@')
    # print(np.sum(np.abs(delta/output_numpy)>0.001))


class NetDDSBack(nn.Cell):
    """Net definition"""

    def __init__(self):
        super(NetDDSBack, self).__init__()
        self.matmul_dds_grad = CusMatmulDDSGrad()

    def construct(self, q, k, local_prob, global_prob, local_prob_grad, global_prob_grad):
        dq, dk = self.matmul_dds_grad(
            q, k, local_prob, global_prob, local_prob_grad, global_prob_grad)
        return dq, dk


def matmul_dds_grad1(q, k, local_prob, global_prob, local_prob_grad, global_prob_grad):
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
    # prob bs, heads, seq_len, block_size+global_size
    prob = np.concatenate((local_prob, global_prob), axis=-1)
    prob_grad = np.concatenate((local_prob_grad, global_prob_grad),
                               axis=-1)  # prob_grad bs, heads, seq_len, block_size+global_size
    d_prob = prob * prob_grad  # grad_softmax * softmax
    d_prob_sum = np.sum(d_prob, axis=-1)  # sum(grad_softmax * softmax)

    d_prob_sum = d_prob_sum.reshape((bs, heads, seq_len, 1))
    #     d_prob_sum = 2
    d_prob_2 = d_prob_sum * prob  # sum(grad_softmax * softmax) * softmax
    # print(d_prob_sum.shape)
    # grad_softmax * softmax - sum(grad_softmax * softmax) * softmax
    ds = d_prob - d_prob_2

    local_ds = ds[:, :, :, 0:64]  # bs, heads, seq_len, block_size
    global_ds = ds[:, :, :, 64:]  # bs, heads, seq_len, global_size
    # print(local_ds[0, 0, 0:16, 48:64])

    # global dq calculation
    # dw X K.T
    # bs, heads, size_per_head, global_size
    global_k = np.ones((bs, heads, size_per_head, 256))
    for b in range(bs):
        for head in range(heads):
            global_idx = 3 - head % 4
            for block in range(block_num):
                global_k[b, head, :, 16 * block:16 * block + 16] = k[b, head, :, 64 * block + 16 *
                                                                     global_idx:64 * block + 16 * global_idx + 16]

    # bs, heads, global_size, size_per_head
    global_k = global_k.transpose((0, 1, 3, 2))

    # bs, heads, seq_len, size_per_head
    dq_global = np.matmul(global_ds, global_k)

    # local dq calculation
    k_local = k.reshape((bs, heads, size_per_head, block_num, block_size))
    # bs, heads, block_num, size_per_head, block_size
    k_local = k_local.transpose((0, 1, 3, 2, 4))
    # bs, heads, block_num, block_size, size_per_head
    k_local = k_local.transpose((0, 1, 2, 4, 3))
    # local_ds (bs, heads, seq_len, block_size)
    local_ds_shape = (bs, heads, block_num, block_size, block_size)
    local_ds = local_ds.reshape(local_ds_shape)
    # bs, heads, block_num, block_size, size_per_head
    local_dq = np.matmul(local_ds, k_local)
    # print(k_local[0, 0, 0, 0:16, 16:32])
    # bs, heads, seq_len, size_per_head
    dq_shape = (bs, heads, seq_len, size_per_head)

    local_dq = local_dq.reshape(dq_shape)  # bs, heads, seq_len, size_per_head

    dq = dq_global + local_dq  # bs, heads, seq_len, size_per_head

    # dk calculation q.T X dw
    # global dk calculation
    q = q.reshape(new_q_shape)
    q = q.transpose((0, 2, 3, 1))  # bs, heads, size_per_head, seq_len
    # bs, heads, size_per_head, global_size
    dk_global = np.matmul(q, global_ds)

    # local dk calculation
    q_local = q.reshape((bs, heads, size_per_head, block_num, block_size))
    # bs, heads, block_num, size_per_head, block_size
    q_local = q_local.transpose((0, 1, 3, 2, 4))
    # bs, heads, block_num, size_per_head, block_size
    dk_local = np.matmul(q_local, local_ds)

    # bs, heads, size_per_head, block_num, block_size
    dk_local = dk_local.transpose((0, 1, 3, 2, 4))
    # bs, heads, size_per_head, seq_len
    dk_shape = (bs, heads, size_per_head, seq_len)
    dk_local = dk_local.reshape(dk_shape)  # bs, heads, size_per_head, seq_len

    # dk calculation
    for b in range(bs):
        for head in range(heads):
            global_idx = 3 - head % 4
            for block in range(block_num):
                dk_local[b, head, :, 64 * block + 16 * global_idx:64 * block + 16 * global_idx + 16] += \
                    dk_global[b, head, :, 16 * block:16 * block + 16]

    return dq, dk_local


def test_net2():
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
    q_test_b1_h1_zN = q_test_b1_h1.reshape(
        (bs * seq_len // 16, 16, heads * size_per_head // 16, 16))
    q_test_b1_h1_zN = np.transpose(q_test_b1_h1_zN, (2, 0, 1, 3))
    q = q_test_b1_h1_zN.astype(np.float16)

    k_test_b1_h1 = np.random.rand(bs, seq_len, heads * size_per_head)
    k_test_b1_h1 = k_test_b1_h1 / 10.0
    np.save('k_test_b1_h1.npy', k_test_b1_h1)
    k_test_b1_h1_nZ = k_test_b1_h1.reshape(
        (bs * seq_len // 16, 16, heads * size_per_head // 16, 16))
    k_test_b1_h1_nZ = np.transpose(k_test_b1_h1_nZ, (2, 0, 1, 3))
    k = k_test_b1_h1_nZ.astype(np.float16)

    local_prob_test_b1_h1 = np.random.rand(
        bs, heads, block_num, block_size, block_size)
    local_prob_test_b1_h1 = local_prob_test_b1_h1 / 10.0
    np.save('local_prob_test_b1_h1.npy', local_prob_test_b1_h1)
    local_prob_test_b1_h1_zN = local_prob_test_b1_h1.reshape(
        (bs, heads, block_num, block_size // 16, 16, block_size // 16, 16))
    local_prob_test_b1_h1_zN = np.transpose(
        local_prob_test_b1_h1_zN, (0, 1, 2, 5, 3, 4, 6))
    np.save('local_prob_test_b1_h1_zN.npy', local_prob_test_b1_h1_zN)
    local_prob = local_prob_test_b1_h1_zN.astype(np.float16)

    global_prob_test_b1_h1 = np.random.rand(
        bs, heads, block_num, block_size, global_size)
    global_prob_test_b1_h1 = global_prob_test_b1_h1 / 10.0
    np.save('global_prob_test_b1_h1.npy', global_prob_test_b1_h1)
    global_prob_test_b1_h1_zN = global_prob_test_b1_h1.reshape(
        (bs, heads, block_num, block_size // 16, 16, global_size // 16, 16))
    global_prob_test_b1_h1_zN = np.transpose(
        global_prob_test_b1_h1_zN, (0, 1, 2, 5, 3, 4, 6))
    np.save('global_prob_test_b1_h1_zN.npy', global_prob_test_b1_h1_zN)
    global_prob = global_prob_test_b1_h1_zN.astype(np.float16)

    local_prob_test_b1_h1_grad = np.random.rand(
        bs, heads, block_num, block_size, block_size)
    local_prob_test_b1_h1_grad = local_prob_test_b1_h1_grad / 10.0
    np.save('local_prob_test_b1_h1_grad.npy', local_prob_test_b1_h1_grad)
    local_prob_test_b1_h1_grad_zN = local_prob_test_b1_h1_grad.reshape(
        (bs, heads, block_num, block_size // 16, 16, block_size // 16, 16))
    local_prob_test_b1_h1_grad_zN = np.transpose(
        local_prob_test_b1_h1_grad_zN, (0, 1, 2, 5, 3, 4, 6))
    np.save('local_prob_test_b1_h1_grad_zN.npy', local_prob_test_b1_h1_grad_zN)
    # local_prob_grad = local_prob_test_b1_h1_grad_zN.astype(np.float16)

    global_prob_test_b1_h1_grad = np.random.rand(
        bs, heads, block_num, block_size, global_size)
    global_prob_test_b1_h1_grad = global_prob_test_b1_h1_grad / 10.0
    np.save('global_prob_test_b1_h1_grad.npy', global_prob_test_b1_h1_grad)
    global_prob_test_b1_h1_grad_zN = global_prob_test_b1_h1_grad.reshape(
        (bs, heads, block_num, block_size // 16, 16, global_size // 16, 16))
    global_prob_test_b1_h1_grad_zN = np.transpose(
        global_prob_test_b1_h1_grad_zN, (0, 1, 2, 5, 3, 4, 6))
    np.save('global_prob_test_b1_h1_grad_zN.npy',
            global_prob_test_b1_h1_grad_zN)
    # global_prob_grad = global_prob_test_b1_h1_grad_zN.astype(np.float16)

    # real_dq, real_dk = matmul_dds_grad(q_test_b1_h1, k_test_b1_h1, local_prob_test_b1_h1, global_prob_test_b1_h1,
    #                                    local_prob_test_b1_h1_grad, global_prob_test_b1_h1_grad)

    matmul_dds_grad = NetDDSBack()
    dq, dk = matmul_dds_grad(Tensor(q), Tensor(k), Tensor(local_prob), Tensor(global_prob),
                             Tensor(local_prob), Tensor(global_prob))
    dq_np = dq.asnumpy()
    dk_np = dk.asnumpy()
    np.save('lc_out.npy', dq_np)
    np.save('gc_out.npy', dk_np)
    print("local output: ", dq[0, 0])
    print("global output: ", dk[0, 0])


class NetDDS(nn.Cell):
    """Net definition"""

    def __init__(self, bs, heads):
        super(NetDDS, self).__init__()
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
    q_test_b1_h1_zN = q_test_b1_h1.reshape(
        (bs * seq_len // 16, 16, heads * size_per_head // 16, 16))
    q_test_b1_h1_zN = np.transpose(q_test_b1_h1_zN, (2, 0, 1, 3))
    q = q_test_b1_h1_zN.astype(np.float16)   # 为Q做分形

    k_test_b1_h1 = np.random.rand(bs, seq_len, heads * size_per_head)
    k_test_b1_h1 = k_test_b1_h1 / 10.0
    k_test_b1_h1_nZ = k_test_b1_h1.reshape(
        (bs * seq_len // 16, 16, heads * size_per_head // 16, 16))
    k_test_b1_h1_nZ = np.transpose(k_test_b1_h1_nZ, (2, 0, 1, 3))
    k = k_test_b1_h1_nZ.astype(np.float16)  # 为K做分形

    local_mask_original = np.tril(
        np.ones((bs * block_num, block_size, block_size), dtype=np.float16))
    local_mask_original = -10000 * (1 - local_mask_original)
    local_mask_original = local_mask_original.reshape(
        (bs, block_num, block_size, block_size))
    local_mask_original = np.transpose(local_mask_original, (0, 2, 1, 3))
    local_mask_original = local_mask_original.reshape(
        (bs * block_size, block_num * block_size))
    local_mask_fx = local_mask_original.reshape(
        (bs * block_size // 16, 16, block_num * block_size // 16, 16))
    local_mask = np.transpose(local_mask_fx, (2, 0, 1, 3))
    local_mask = local_mask.astype(np.float32)

    global_mask_original = np.ones((seq_len, global_size), dtype=np.float16)
    for i in range(seq_len):
        for j in range(global_size):
            if i // 16 >= (j // 16 + 1) * 4:
                global_mask_original[i, j] = 0

    global_mask_original = -10000 * global_mask_original
    global_mask_fx = global_mask_original.reshape(
        (seq_len // 16, 16, global_size // 16, 16))
    global_mask = np.transpose(global_mask_fx, (2, 0, 1, 3))
    global_mask = np.repeat(global_mask[np.newaxis, :, :, :, :,
                                        ], bs, axis=0)
    global_mask = global_mask.reshape(
        (bs * global_size // 16, seq_len // 16, 16, 16))
    global_mask = global_mask.astype(np.float32)
    # np.save('real_mask.npy', global_mask)

    local_prob_test_b1_h1_grad = np.random.rand(
        bs, heads, block_num, block_size, block_size)
    local_prob_test_b1_h1_grad = local_prob_test_b1_h1_grad / 10.0
    local_prob_test_b1_h1_grad_zN = local_prob_test_b1_h1_grad.reshape(
        (bs, heads, block_num, block_size // 16, 16, block_size // 16, 16))
    local_prob_test_b1_h1_grad_zN = np.transpose(
        local_prob_test_b1_h1_grad_zN, (0, 1, 2, 5, 3, 4, 6))
    # local_prob_grad = local_prob_test_b1_h1_grad_zN.astype(np.float16)

    global_prob_test_b1_h1_grad = np.random.rand(
        bs, heads, block_num, block_size, global_size)
    global_prob_test_b1_h1_grad = global_prob_test_b1_h1_grad / 10.0
    global_prob_test_b1_h1_grad_zN = global_prob_test_b1_h1_grad.reshape(
        (bs, heads, block_num, block_size // 16, 16, global_size // 16, 16))
    global_prob_test_b1_h1_grad_zN = np.transpose(
        global_prob_test_b1_h1_grad_zN, (0, 1, 2, 5, 3, 4, 6))
    # global_prob_grad = global_prob_test_b1_h1_grad_zN.astype(np.float16)

    matmul_dds = NetDDS(bs, heads)
    # grad = ops.GradOperation(get_all=True)
    #
    # dq, dk = grad(matmul_dds)(Tensor(q), Tensor(k), Tensor(local_mask), Tensor(global_mask))
    #
    # print("dq output: ", dq[0, 0])
    # print("dk output: ", dk[0, 0])
    # dq_np = dq.asnumpy()
    # dk_np = dk.asnumpy()
    #
    # np.save('dq_tik.npy', dq_np)
    # np.save('dk_tik.npy', dk_np)

    lc, gc = matmul_dds(Tensor(q), Tensor(k), Tensor(
        local_mask), Tensor(global_mask))
    lc_np = lc.asnumpy()
    gc_np = gc.asnumpy()
    np.save('lc_out.npy', lc_np)
    np.save('gc_out.npy', gc_np)
    print("local output: ", lc_np[0, 0, 0, 0, 0])
    print("global output: ", gc_np[0, 0, 0, 0, 0])
