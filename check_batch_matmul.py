import numpy as np
from mindspore import Tensor
import mindspore.ops as ops
import mindspore.context as context
from numpy.core.fromnumeric import size, transpose
from mindspore.nn import Cell
import random
random.seed(0)
import matplotlib.pyplot as plt

def generate_only_one_block_mask(size=10240, dense_len=1024):
    mask = np.zeros((size, size), dtype=bool)
    start_m = random.randint(0, size - dense_len)
    start_n = random.randint(0, size - dense_len)

    mask[start_m:start_m+dense_len, start_n:start_n+dense_len]=1
    print("mask generate ends")
    
    return mask

def generate_two_block_mask(size=10240, dense_len=1024):
    mask = np.zeros((size, size), dtype=bool)
    start_m = random.randint(0, size/4);
    start_n = random.randint(0, size/4);

    mask[start_m:start_m+dense_len, start_n:start_n+dense_len]=1

    start_m = random.randint(size/4*3, size - dense_len);
    start_n = random.randint(size/4*3, size - dense_len);
    mask[start_m:start_m+dense_len, start_n:start_n+dense_len]=1

    print("mask generate ends")
    
    return mask


def generate_n_block_mask(size=10240, dense_len=1024, n=1):
    mask = np.zeros((size, size), dtype=bool)
    for i in range(n):
        start= i*dense_len*2
        mask[start:start+dense_len, start:start+dense_len]=1

    print("mask generate ends")
    
    return mask

def generate_nx2_block_mask(size=10240, dense_len=1024, num=1):
    mask = np.zeros((size, size), dtype=bool)
    m = size/(dense_len*3);
    n = size/(dense_len*3);

    cnt=0
    for i in range(int(m/2)):
        for j in range(int(n)):
            start_m= i*dense_len*4
            start_n= j*dense_len*2
            mask[start_m:start_m+2*dense_len, start_n:start_n+dense_len]=1
            cnt +=1
            if(cnt>=num):
                break
        if(cnt>=num):
            break
    print("cnt is ", cnt)

    
    cnt=0
    for i in range(int(m/2), int(m)):
        for j in range(int(n)):
            start_m= i*dense_len*2
            start_n= j*dense_len*4
            mask[start_m:start_m+dense_len, start_n:start_n+2*dense_len]=1
            cnt +=1
            if(cnt>=num):
                break
        if(cnt>=num):
            break

    print("mask generate ends")
    
    return mask

def generate_fix_mask(size, num_local_atten, num_global_atten, is_bidirection=True):
    mask = np.zeros((size, size), dtype=bool)
    
    for i in range(0, size, num_local_atten):
        #local attention
        for j in range(num_local_atten):

            if is_bidirection:
                K = num_local_atten
            else:
                K = j

            mask[i+j, i:i+j+1] =1
            # for k in range(K):
            #     y = i + j
            #     x = i + k
            #     mask[y:(y+1), x:(x+1)] = 1
            
        #global attention
        x2 = min(i + num_local_atten, size)
        x1 = i + num_local_atten - num_global_atten

        if is_bidirection:
            mask[x2:, x1:x2] = 1
        else:
            print('ERROR! TO DO')
            mask[x2:, x1:x2] = 1
    return mask

def generate_stride_mask(size, num_local_atten,stride, num_global_atten=1):
    mask = np.zeros((size, size), dtype=bool)
    #local attention
    for i in range(0, num_local_atten):
        for j in range(0, size - i):
            mask[(j + i) :(j + i + 1), j :(j + 1) ] = 1
    #global attention
    num = (size - num_local_atten+stride-1+num_global_atten-1) // (stride-1+num_global_atten)
    for i in range(0, num):
        for j in range(0, num_global_atten):
            for k in range(0, size - i*(stride-1+num_global_atten) -num_local_atten- j):
                mask[
                (k + i * (stride-1+num_global_atten)+num_local_atten+ j) :(k + i* (stride-1+num_global_atten) +num_local_atten+j+ 1),
                k :(k + 1) ] = 1
    return mask

def generate_stride_mask_global(size, num_local_atten,stride, num_global_atten=1):
    mask = np.zeros((size, size), dtype=bool)
    # #local attention
    # for i in range(0, num_local_atten):
    #     for j in range(0, size - i):
    #         mask[(j + i) :(j + i + 1), j :(j + 1) ] = 1
    #global attention
    num = (size - num_local_atten+stride-1+num_global_atten-1) // (stride-1+num_global_atten)
    for i in range(0, 1):
        for j in range(0, num_global_atten):
            for k in range(0, size - i*(stride-1+num_global_atten) -num_local_atten- j):
                mask[
                (k + i * (stride-1+num_global_atten)+num_local_atten+ j) :(k + i* (stride-1+num_global_atten) +num_local_atten+j+ 1),
                k :(k + 1) ] = 1
    return mask

def expand_by_granularity(mask, granularity):
    old_shape = mask.shape
    new_shape = (old_shape[0] * granularity[0], old_shape[1] * granularity[1])
    new_mask = np.zeros(new_shape)
    for i in range(old_shape[0]):
        for j in range(old_shape[1]):
            new_mask[i*granularity[0]:(i+1)*granularity[0], j*granularity[1]:(j+1)*granularity[1]] = mask[i, j]
    return new_mask


def totuple(arr_np):
    t = tuple(arr_np.reshape(1, -1)[0])
    return tuple(map(bool, t))

# context.set_context(device_target="GPU", device_id=3, mode=context.PYNATIVE_MODE)
from mindspore.profiler import Profiler
context.set_context(device_target="GPU", device_id=0, mode=context.GRAPH_MODE)
context.set_context(save_graphs=True)
context.set_context(enable_graph_kernel=True, graph_kernel_flags="--enable_cluster_ops=BatchMatMul")
profiler = Profiler()

# context.set_context(graph_kernel_flags="--opt_level=0 --dump_as_text")
# x = Tensor(np.ones([1,3,3,4]).astype(np.float32))
# y = Tensor(np.ones([1,3,3,4]).astype(np.float32))
# print(ops.add(x, y))


# x1 = Tensor(np.ones([32, 2])).astype(np.float32)
# x2 = Tensor(np.ones([32, 2])).astype(np.float32)
# x3 = Tensor(np.ones([32, 2])).astype(np.float32)

# print(ops.TensorAdd3ZYY()(x1, x2, x3))

def generate_BSLongformer_mask(size, num_sliding_window_blocks=2, global_block_indices=[0],global_block_end_indices=None):
    mask = np.zeros((size, size), dtype=bool)
    w = num_sliding_window_blocks
    for row in range(0, size):
        start = max(0, row - w)
        end = min(row + w + 1, size)
        mask[ row, start:end] = 1
    if (global_block_end_indices is None):
            for idx in global_block_indices:
                if (idx < size):
                    mask[idx, :] = 1
                    mask[:, idx] = 1
    else:
        for (start_idx, end_idx) in enumerate(zip(global_block_indices, global_block_end_indices)):
            if (start_idx < size):
                end_idx = min(end_idx, size)
                mask[start_idx:end_idx, :] = 1
                mask[ :, start_idx:end_idx] = 1
    return mask

def generate_BigBird_mask(size,num_random_blocks=0, num_sliding_window_blocks=2,num_global_blocks=1):
    mask = np.zeros((size, size), dtype=bool)
    w = num_sliding_window_blocks 
    for row in range(0, size):
        start = max(0, row - w)
        end = min(row + w + 1, size)
        mask[row, start:end] = 1
    mask[0:num_global_blocks, :] = 1
    mask[:, 0:num_global_blocks] = 1
    for row in range(0, size):
        rnd_cols = random.sample(range(0, size), num_random_blocks)
        mask[row, rnd_cols] = 1
    return mask


############################################################################################################################################

def test_input_space():
    batch = 1
    num_head = 4
    seq_len_M = 4096
    seq_len_N = 2048
    hidden_size = 4096
    granularity_size = 32

    shape = (batch * num_head, seq_len_M, seq_len_N, hidden_size)
    granularity = (granularity_size, seq_len_N, granularity_size)

    #W_mask = np.ones((seq_len_M//granularity[0], hidden_size//granularity[2]), dtype=bool)
    I_mask = np.ones((seq_len_N//granularity[1], hidden_size//granularity[2]), dtype=bool)
    O_mask = np.ones((seq_len_M//granularity[0], seq_len_N//granularity[1]), dtype=bool)

    W_mask = generate_BigBird_mask(seq_len_M // granularity[0],num_random_blocks=2, num_sliding_window_blocks=2,num_global_blocks=1)
    #O_mask = generate_stride_mask(seq_len_M // granularity[0],num_local_atten=4,stride=16,num_global_atten=1)
    #W_mask = generate_stride_mask(seq_len_M // granularity[0], num_local_atten=4,stride=16,num_global_atten=1)
    #W_mask = generate_fix_mask(seq_len_M // granularity[0], num_local_atten=8, num_global_atten=1)
    # I_mask = generate_stride_mask(seq_len_N // granularity[1],num_local_atten=4,stride=16,num_global_atten=1)

    print(np.sum(W_mask!=0))
    print(np.sum(W_mask==0))
    print(W_mask.shape[0], W_mask.shape[1] )
    print("sparsity is {}".format( np.sum(W_mask==0)/W_mask.shape[0]/W_mask.shape[1] )  )
    print("sparsity is {}".format( np.sum(O_mask==0)/O_mask.shape[0]/O_mask.shape[1] )  )
    plt.matshow(W_mask, cmap=plt.cm.Reds)
    plt.savefig("xx.jpg")
    # exit()
    
    # W_np = Tensor(np.random.randint(10, size=(batch*num_head, seq_len_M, hidden_size)).astype(np.float16))
    # W_np = Tensor(np.ones((batch*num_head, seq_len_M, hidden_size)).astype(np.float16))
    # I_np = Tensor(np.random.randint(10, size=(batch*num_head, seq_len_N, hidden_size)).astype(np.float16))

    W_np = Tensor(np.ones((batch*num_head, seq_len_M, hidden_size)).astype(np.float16))
    I_np = Tensor(np.random.uniform(size=(batch*num_head, seq_len_N, hidden_size)).astype(np.float16))
    # I_np = Tensor(np.ones((batch*num_head, seq_len_N, hidden_size)).astype(np.float16))
    print(W_np.shape)
    print(W_mask.shape)

    # for i in range(seq_len_M//granularity[0]):
    #     for j in range(hidden_size//granularity[2]):
    #         if(W_mask[i][j]==0):
    #             W_np[:, i*granularity[0]:(i+1)*granularity[0], j*granularity[2]:(j+1)*granularity[2]]=0

    # for i in range(seq_len_N//granularity[1]):
    #     for j in range(hidden_size//granularity[2]):
    #         if(I_mask[i][j]==0):
    #             I_np[:, i*granularity[1]:(i+1)*granularity[1], j*granularity[2]:(j+1)*granularity[2]]=0
    
    W_np =W_np.asnumpy()
    I_np =I_np.asnumpy()
    I_mask_big = expand_by_granularity(I_mask, [granularity[1], granularity[2]])
    W_mask_big = expand_by_granularity(W_mask, [granularity[0], granularity[2]])
    W_np[:,np.logical_not(W_mask_big)] = 0
    I_np[:,np.logical_not(I_mask_big)] = 0
    W_np = Tensor(W_np)
    I_np = Tensor(I_np)

    print("data set 0 ")
    # print(W_mask)
    # print(I_mask)
    # for i in range(seq_len_M):
    #     for j in range(hidden_size):
    #         print(W_np[0][i][j], end=" ")
    #     print('\n')

    # for i in range(seq_len_N):
    #     for j in range(hidden_size):
    #         print(I_np[0][i][j], end=" ")
    #     print('\n')

     

    sbmm = ops.SparseBatchMatMul(Tensor(W_mask), Tensor(I_mask), Tensor(O_mask), granularity=granularity, transpose_x2=True)
    class SBMM(Cell):
        def __init__(self):
            super(SBMM, self).__init__()
            self.matmul = sbmm
        def construct(self, x, y):
            return self.matmul(x, y)
            
    O_sbmm = SBMM()(W_np, I_np).asnumpy()
    print("test_dim3_space ends")
    

    bmm = ops.BatchMatMul(transpose_b=True) 
    class BMM(Cell):
        def __init__(self):
            super(BMM, self).__init__()
            self.matmul = bmm
        def construct(self, x, y):
            return self.matmul(x, y)
    O_bmm = BMM()(W_np, I_np).asnumpy()
    O_mask_big = expand_by_granularity(O_mask, granularity[0:2])
    O_bmm[:,np.logical_not(O_mask_big)] = 0
    O_sbmm[:,np.logical_not(O_mask_big)] = 0
    print(type(O_sbmm), O_sbmm.shape)

    
    # def print_mask(Out):
    #     output_mask = Out[0] == 0
    #     output_granularity = np.zeros((output_mask.shape[0] // granularity[0], output_mask.shape[1] // granularity[1]))
    #     for i in range(output_granularity.shape[0]):
    #         for j in range(output_granularity.shape[1]):
    #             output_granularity[i, j] = not np.any(output_mask[i*granularity[0]:(i+1)*granularity[0], j*granularity[1]:(j+1)*granularity[1]] != 0)
    #     print(output_granularity.astype(int))
    # print_mask(O_bmm)
    # print_mask(O_sbmm)
    

    np.set_printoptions(threshold=np.inf)
    np.testing.assert_allclose(O_sbmm, O_bmm, rtol=1e-2)
    print('Result Correct!')
    profiler.analyse()

############################################################################################################################################

def test_output_space():
    batch = 1
    num_head = 8
    seq_len_M = 128
    seq_len_N = 128
    hidden_size = 128

    shape = (batch * num_head, seq_len_M, seq_len_N, hidden_size)
    granularity = (16, 16, hidden_size)

    W_mask = np.ones((seq_len_M//granularity[0], hidden_size//granularity[2]), dtype=bool)
    I_mask = np.ones((seq_len_N//granularity[1], hidden_size//granularity[2]), dtype=bool)
    #O_mask = np.ones((seq_len_M//granularity[0], seq_len_N//granularity[1]), dtype=bool)

    O_mask = generate_BigBird_mask(seq_len_M // granularity[0],num_random_blocks=2, num_sliding_window_blocks=2,num_global_blocks=1)
    #O_mask = generate_stride_mask(seq_len_M // granularity[0], num_local_atten=4,stride=8,num_global_atten=1)
    print(np.sum(O_mask!=0))
    print(np.sum(O_mask==0))
    print(O_mask.shape[0], O_mask.shape[1] )
    print("sparsity is {}".format( np.sum(O_mask==0)/O_mask.shape[0]/O_mask.shape[1] )  )
    plt.matshow(O_mask, cmap=plt.cm.Reds)
    plt.savefig("xx2.jpg")
    # exit()
    
    W_np = Tensor(np.ones((batch*num_head, seq_len_M, hidden_size)).astype(np.float16))
    I_np = Tensor(np.ones((batch*num_head, seq_len_N, hidden_size)).astype(np.float16))
     

    sbmm = ops.SparseBatchMatMul(Tensor(W_mask), Tensor(I_mask), Tensor(O_mask), granularity=granularity, transpose_x2=True)
    class SBMM(Cell):
        def __init__(self):
            super(SBMM, self).__init__()
            self.matmul = sbmm
        def construct(self, x, y):
            return self.matmul(x, y)
            
    O_sbmm = SBMM()(W_np, I_np).asnumpy()
    print("test_dim3_space ends")
    

    bmm = ops.BatchMatMul(transpose_b=True) 
    class BMM(Cell):
        def __init__(self):
            super(BMM, self).__init__()
            self.matmul = bmm
        def construct(self, x, y):
            return self.matmul(x, y)
    O_bmm = BMM()(W_np, I_np).asnumpy()
    O_mask_big = expand_by_granularity(O_mask, granularity[0:2])
    O_bmm[:,np.logical_not(O_mask_big)] = 0
    O_sbmm[:,np.logical_not(O_mask_big)] = 0
    np.testing.assert_allclose(O_sbmm, O_bmm, rtol=1e-2)
    print('result correct!')
    print(O_sbmm.shape)
    profiler.analyse()


############################################################################################################################################

import sys
args = sys.argv[1:]
if(len(args) == 0):
    # test_output_space()
    test_input_space()
elif(args[0] == 'input'):
    test_input_space()
elif(args[0] == 'output'):
    test_output_space()
else:
    print('error args: {}'.format(args))

