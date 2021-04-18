import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
# Import the definition of the CusSquare primtive.
from cus_dsd import DSDMatmul
context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
import mindspore.ops as ops

class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.matmul = DSDMatmul()

    def construct(self, input_w1, input_w2, input_v):
        return self.matmul(input_w1, input_w2, input_v)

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
    batch_size = 1
    head = 1
    block_num = 2048//64
    block_size = 64
    head_size = 64
    global_size = 512
    v_embedding = 128 # 128
    seq_len = 2048
    # 12
    # 21

    np.random.seed(77)
    w1 = np.random.random((batch_size,head,seq_len,block_size)).astype(np.float16)  # 前向分型好的输入
    w2 = np.random.random((batch_size,head,seq_len,global_size)).astype(np.float16)  # 前向分型好的输入
    v = np.random.random((batch_size * seq_len, head * v_embedding)).astype(np.float16)  # 前向分型好的输入
    d_a = np.random.random((batch_size, head, seq_len, v_embedding)).astype(np.float16)
    # d_a = np.zeros((batch_size, head, seq_len, v_embedding)).astype(np.float16)

    # numpy
    v1 = np.reshape(v, (batch_size, seq_len, head, v_embedding))

    local_output = np.zeros((batch_size, head, seq_len, v_embedding))
    global_output = np.zeros((batch_size, head, seq_len, v_embedding), dtype=np.float16)
    #
    for b in range(batch_size):
        for h in range(head):
            for n in range(block_num):
                w_i = w1[b, h, n * block_size:(n + 1) * block_size, :]
                v_i = v1[b, n * block_size:(n + 1) * block_size, h, :]
                local_output[b, h, n * block_size:(n + 1) * block_size, :] = w_i.dot(v_i)

            global_idx = 3 - h % 4
            v_i = np.zeros((global_size, v_embedding))
            for n in range(block_num):
                v_i[n * 16:(n + 1) * 16, :] = v1[b,
                                              n * block_size + global_idx * 16: n * block_size + (1 + global_idx) * 16,
                                              h, :]

            global_output[b, h, :, :] = w2[b, h, :, :].dot(v_i)

    # (batch_size, head, v_embedding // 16, seq_len//16, 16, 16)
    output_numpy = local_output + global_output
    # output_numpy = output_numpy.reshape((batch_size, head, seq_len // 16, 16, v_embedding // 16, 16)).transpose((0, 1, 4, 2, 3, 5))

    w_local = np.reshape(w1,(batch_size, head, block_num, block_size, head_size))
    w_global = np.reshape(w2,(batch_size, head, block_num, block_size, global_size))


    d_w_local_np, d_w_global_np, d_v_np = back_numpy(batch_size, head, seq_len,block_size, block_num, head_size, global_size,v_embedding,
                                                     v, d_a, w_global, w_local)

    d_w_local_np = np.reshape(d_w_local_np, (batch_size, head, block_num, block_size//16, 16, head_size//16, 16)).transpose((0,1,2,5,3,4,6))

    # (batch_size, head, block_num, global_size // 16, head_size // 16, 16, 16)
    # (bs, head, seq_len, global_size)
    d_w_global_np = np.reshape(d_w_global_np, (batch_size, head, block_num, block_size//16, 16,global_size//16, 16)).transpose((0,1,2,5,3,4,6))

    # (batch_size, seq_len // 16, head, v_embedding // 16, 16, 16)
    # (bs, head, seq_len, v_embd)
    d_v_np = np.reshape(d_v_np, (batch_size, head, seq_len//16, 16, v_embedding//16, 16)).transpose((0,2,1,4,5,3)).reshape((batch_size*seq_len//16, head*v_embedding//16, 16, 16))


    w1 = np.reshape(w1,
                    (batch_size, head, block_num, block_size//16, 16, head_size//16, 16)).transpose((0,1,2,5,3,4,6))
    w2 = np.reshape(w2,
                    (batch_size, head, block_num, head_size//16, 16, global_size//16, 16)).transpose((0,1,2,5,3,4,6))
    v = np.reshape(v,
                   (batch_size*seq_len//16, 16, head*v_embedding//16, 16)).transpose((0,2,3,1))
    d_a_gm = np.reshape(d_a, (batch_size, head, seq_len // 16, 16, v_embedding // 16, 16)).transpose((0, 1, 4, 2, 3, 5))
    # w1 = np.random.random((1, 2, 16, 4, 4, 16, 16)).astype(np.float16)
    # w2 = np.random.random((1, 2, 16, 16, 4, 16, 16)).astype(np.float16)
    # v = np.random.random((64, 16, 16, 16)).astype(np.float16)
    # print(w1)
    # print('w1:',w1.shape)
    # print('w2:',w2.shape)
    # print('v:',v.shape)
    net = Net()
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
    print(d_w_local_np[-1,-1,-1,-1,-1,:,:])
    print(dw1[-1,-1,-1,-1,-1,:,:])
    print('@@@')
    print(d_w_global_np[-1,-1,-1,-1,-1,:,:])
    print(dw2[-1,-1,-1,-1,-1,:,:])
    print('$$$')
    print(d_v_np[-1,-1,:,:])
    print(dv[-1,-1,:,:])

    print(np.sum(np.abs((d_w_local_np - dw1.asnumpy()) / d_w_local_np) > 0.001))
    print(np.sum(np.abs((d_w_global_np-dw2.asnumpy()) / d_w_global_np) > 0.001))
    print(np.sum(np.abs((d_v_np-dv.asnumpy())/ d_v_np) > 0.001))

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