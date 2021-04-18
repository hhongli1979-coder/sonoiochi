import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
# Import the definition of the CusSquare primtive.
from cus_dsd_back import DSDGrad
context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
import mindspore.ops as ops

class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.backward = DSDGrad()

    def construct(self, w1_gm, w2_gm, v_gm, a_gm, d_a_gm):
        return self.backward(w1_gm, w2_gm, v_gm, a_gm, d_a_gm)


def back_numpy(bs, head, seq_len,block_size, block_num, head_size, global_size, v_embd, v, d_a,
               w_global, w_local):
    d_global = d_a
    d_local = d_a
    v = np.reshape(v, (bs, seq_len, head, v_embd))

    # d_w_local
    d_w_local = np.zeros((bs, head, seq_len, head_size))
    for b in range(bs):
        for h in range(head):
            for w_i in range(block_num):
                da_i = d_local[b, h, w_i*block_size:(w_i+1)*block_size,:]
                v_i_t = np.transpose(v[b, w_i*block_size:(w_i+1)*block_size, h,:])
                d_w_local[b, h, w_i*block_size:(w_i+1)*block_size,:] = da_i.dot(v_i_t)

    # w1_gm = np.random.random((bs, head, block_num, block_size, head_size))

    # d_w_global
    d_w_global = np.zeros((bs, head, seq_len, global_size))
    for b in range(bs):
        for h in range(head):
            global_idx = 3 - h%4
            v_i = np.zeros((global_size, v_embd))
            for n in range(block_num):
                v_i[n*16:(n+1)*16,:] = v[b, n*block_size + global_idx*16: n*block_size + (1+global_idx)*16, h, :]
            v_i_t = np.transpose(v_i)  # v_ebd, global
            da_i = d_global[b,h,:,:]   # seq_len, vebd
            d_w_global[b,h,:,:] = da_i.dot(v_i_t)

    # d_v
    # d_v_global
    w_global = np.reshape(w_global, (bs, head, block_num*block_size, global_size))
    w_local = np.reshape(w_local,(bs, head, block_num * block_size, head_size))

    d_v_global = np.zeros((bs,head,global_size,v_embd))
    d_v = np.zeros((bs, head, seq_len, v_embd))
    for b in range(bs):
        for h in range(head):
            global_idx = 3 - h % 4

            w_global_i = np.transpose(w_global[b, h,:, :])  # globalsize*seqlen
            d_global_i = d_global[b, h, :, :]               # seq * vebd

            d_v_global[b, h, :, :] = w_global_i.dot(d_global_i)

            for w_i in range(block_num):
                d_local_i = d_local[b, h, (block_size*w_i):((w_i+1)*block_size), :]   # blocksize, vebd
                w_local_i = np.transpose(w_local[b, h, (block_size*w_i):((w_i+1)*block_size), :])  # headsize,blocksize
                d_v[b,h,(block_size * w_i):((w_i + 1) * block_size), :] = w_local_i.dot(d_local_i)

                d_v[b, h, ((block_size * w_i)+ (global_idx*16)):((block_size * w_i)+ ((global_idx+1)*16)), :] = \
                    d_v[b, h, ((block_size * w_i) + (global_idx * 16)):((block_size * w_i) + ((global_idx + 1) * 16)), :] + \
                    d_v_global[b, h, (w_i*16):((w_i+1)*16)]

    return d_w_local, d_w_global, d_v


def test_net():
    batch_size = 4
    head = 13
    block_num = 1024//64
    block_size = 64
    head_size = 64
    global_size = 256
    v_embedding = 128 # 128
    seq_len = 1024
    # 12
    # 21

    np.random.seed(77)
    v = np.random.random((batch_size * seq_len, head * v_embedding)).astype(np.float16)
    d_a = np.random.random((batch_size, head, seq_len, v_embedding)).astype(np.float16)
    # d_global = np.random.random((batch_size, head, seq_len, v_embedding)).astype(np.float16)
    w_global = np.random.random((batch_size, head, block_num, block_size, global_size)).astype(np.float16)
    w_local = np.random.random((batch_size, head, block_num, block_size, head_size)).astype(np.float16)


    d_w_local_np, d_w_global_np, d_v_np = back_numpy(batch_size, head, seq_len,block_size, block_num, head_size, global_size,v_embedding,
                                                     v, d_a, w_global, w_local)

    d_w_local_np = np.reshape(d_w_local_np, (batch_size, head, block_num, block_size//16, 16, head_size//16, 16)).transpose((0,1,2,5,3,4,6))

    # (batch_size, head, block_num, global_size // 16, head_size // 16, 16, 16)
    # (bs, head, seq_len, global_size)
    d_w_global_np = np.reshape(d_w_global_np, (batch_size, head, block_num, block_size//16, 16,global_size//16, 16)).transpose((0,1,2,5,3,4,6))
    #
    # # (batch_size, seq_len // 16, head, v_embedding // 16, 16, 16)
    # # (bs, head, seq_len, v_embd)
    d_v_np = np.reshape(d_v_np, (batch_size, head, seq_len//16, 16, v_embedding//16, 16)).transpose((0,2,1,4,5,3)).reshape((batch_size*seq_len//16, head*v_embedding//16, 16, 16))

    # v_gm = np.reshape(v, (batch_size, seq_len // 16, 16, head, v_embedding // 16, 16)).transpose((0,1,3,4,5,2))
    v_gm = np.reshape(v,
                      (batch_size*seq_len//16, 16, head*v_embedding//16, 16)).transpose((0,2,3,1))
    d_a_gm = np.reshape(d_a, (batch_size, head, seq_len//16,16, v_embedding//16,16)).transpose((0,1,4,2,3,5))
    # d_global_gm = np.reshape(d_global, (batch_size, head, seq_len//16,16, v_embedding//16,16)).transpose((0,1,4,2,3,5))
    w1_gm = np.reshape(w_local, (batch_size, head, block_num, block_size//16, 16, head_size//16, 16)).transpose((0,1,2,5,3,4,6))
    w2_gm = np.reshape(w_global, (batch_size, head, block_num, block_size//16,16,global_size//16,16)).transpose((0,1,2,5,3,4,6))

    # # v:小n大z
    # v_gm = np.random.random((batch_size, seq_len // 16, head, v_embedding // 16, 16, 16)).astype(np.float16)
    #
    # 小z大n
    a_gm = np.random.random((batch_size, head, v_embedding // 16, seq_len // 16, 16, 16)).astype(np.float16)




    print('w1_gm:',w1_gm.shape)
    print('w2_gm:',w2_gm.shape)
    print('v_gm:',v_gm.shape)
    print('a_gm:',a_gm.shape)
    print('d_a_gm:',d_a_gm.shape)
    net = Net()
    d_w1_gm, d_w2_gm, d_v_gm = net(Tensor(w1_gm), Tensor(w2_gm), Tensor(v_gm), Tensor(a_gm), Tensor(d_a_gm))
    data1 = d_w1_gm.asnumpy()
    data2 = d_w2_gm.asnumpy()
    data3 = d_v_gm.asnumpy()

    delta_w1 = data1 - d_w_local_np
    delta_w2 = data2 - d_w_global_np
    delta_v = data3 - d_v_np
    print('#'*20)
    print(np.sum(np.abs(delta_w1/d_w_local_np)>0.001))
    print(np.sum(np.abs(delta_w2/d_w_global_np)>0.001))
    print(np.sum(np.abs(delta_v/d_v_np)>0.001))
    # grad = ops.GradOperation(sens_param=True)
    # dw1,dw2,dv = grad(net)(Tensor(w1), Tensor(w2), Tensor(v))

