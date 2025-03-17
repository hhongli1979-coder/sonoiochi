import torch
import torch_npu
import os
import psutil
import torch.distributed as dist
from torch_npu.profiler import ProfilerLevel
from common import print_result, get_dtype, PROFLING_LEVEL, ASYNC_OP
import numpy as np
import time

device = int(os.getenv('LOCAL_RANK'))
torch.npu.set_device(device)
dist.init_process_group(backend='hccl')
result_path = "./torch_result"

OP_LIST = {'sum': dist.ReduceOp.SUM,
            'prod': dist.ReduceOp.PRODUCT,
            'max': dist.ReduceOp.MAX,
            'min': dist.ReduceOp.MIN
            }
PROFLING_LIST = {'level0': ProfilerLevel.Level0,
                'level1': ProfilerLevel.Level1,
                'level2': ProfilerLevel.Level2
                }
def get_op(op):
    op = OP_LIST.get(op, None)
    if op is None:
        raise ValueError("The input args args.op should be efficient, but got '{op}'.")
    return op


rank = dist.get_rank()
size = dist.get_world_size()
pid = os.getpid()
process = psutil.Process(pid)
host_start = 0
dev_start = 0
start_time = 0
host_end = 0
dev_end = 0

def test_begin():
    """the test_begin function"""
    global host_start
    global dev_start
    memory_info = process.memory_info()
    host_start = memory_info.rss 
    dev_start = torch_npu.npu.max_memory_allocated()


def time_start():
    """the time_start function"""
    global start_time
    torch.npu.synchronize()
    start_time = time.time()


def test_end(data_size, iters):
    """the test_end function"""
    global host_start
    global dev_start
    global start_time
    torch.npu.synchronize()
    end_time = time.time()
    execution_time = 1000 * 1000 * (end_time - start_time) / iters
    dev_end = torch_npu.npu.max_memory_allocated()
    memory_info = process.memory_info()
    host_end = memory_info.rss
    print_result(data_size, execution_time, dev_end - dev_start, host_end - host_start)


def profiler_decorator(func):
    """the profiler_decorator function"""
    def wrapper(*args, **kwargs):
        if args[0] != 0:
            #print(f"start profling Calling {func.__name__} with args: {args}, {kwargs}")
            print(f"start profling Calling {func.__name__} with args: {args}")
            experimental_config = torch_npu.profiler._ExperimentalConfig(profiler_level=PROFLING_LIST.get(PROFLING_LEVEL, ProfilerLevel.Level0), data_simplification=False)
            with torch_npu.profiler.profile(
                    activities=[
                            torch_npu.profiler.ProfilerActivity.CPU,
                            torch_npu.profiler.ProfilerActivity.NPU
                        ],
                    schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
                    experimental_config = experimental_config,
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(result_path)
                ) as prof:
                func(*args, **kwargs)
                prof.step()
        else:
            func(*args, **kwargs)
        return
    return wrapper


@profiler_decorator
def all_reduce_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the all_reduce_case function"""
    for i in range(steps):
        sum_output_handle = dist.all_reduce(input1, op=op, async_op=ASYNC_OP)


def test_all_reduce_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """

    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu() / 1000

    all_reduce_case(0, input1=input_tensor, op=op, steps=warmup)
    
    time_start()
    all_reduce_case(profling, input1=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_all_reduce(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_all_reduce function"""
    print("Hello test_all_reduce!")
    while begin_size <= end_size:
        test_all_reduce_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_reduce!")


@profiler_decorator
def all_gather_into_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the all_gather_into_tensor_case function"""
    for i in range(steps):
        sum_output_handle = dist.all_gather_into_tensor(input1, input2, async_op=ASYNC_OP)

def test_all_gather_into_tensor_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(ranks * data_size // dtype().itemsize)).astype(dtype)).npu() / 1000
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu() / 1000

    all_gather_into_tensor_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    all_gather_into_tensor_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_all_gather_into_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_all_gather_into_tensor function"""
    print("Hello test_all_gather_into_tensor!")
    while begin_size <= end_size:
        test_all_gather_into_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_gather_into_tensor!")


@profiler_decorator
def reduce_scatter_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the reduce_scatter_tensor_case function"""
    for i in range(steps):
        sum_output_handle = dist.reduce_scatter_tensor(input1, input2, op=op, async_op=ASYNC_OP)

def test_reduce_scatter_tensor_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu() / 1000
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu() / 1000

    reduce_scatter_tensor_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    reduce_scatter_tensor_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_reduce_scatter_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_reduce_scatter_tensor function"""
    print("Hello test_reduce_scatter_tensor!")
    while begin_size <= end_size:
        test_reduce_scatter_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_reduce_scatter_tensor!")


def test_init_process_group(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_init_process_group function"""
    print("Hello test_init_process_group!")
    test_begin()
    dist.destroy_process_group()
    time_start()
    for i in range(iters):
        dist.init_process_group()
    test_end(begin_size, iters)
    dist.destroy_process_group()
    print("end test_init_process_group!")


def test_destroy_process_group(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_destroy_process_group function"""
    print("Hello test_destroy_process_group!")
    test_begin()
    time_start()
    for i in range(iters):
        dist.destroy_process_group()
    test_end(begin_size, iters)
    print("end test_destroy_process_group!")


def test_get_rank(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_get_rank function"""
    print("Hello test_get_rank!")
    test_begin()
    for i in range(warmup):
        dist.get_rank()
    time_start()
    for i in range(iters):
        dist.get_rank()
    test_end(begin_size, iters)
    print("end test_get_rank!")


def test_get_world_size(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_get_world_size function"""
    print("Hello test_get_world_size!")
    test_begin()
    for i in range(warmup):
        dist.get_world_size()
    time_start()
    for i in range(iters):
        dist.get_world_size()
    test_end(begin_size, iters)
    print("end test_get_world_size!")


def test_new_group(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_new_group function"""
    print("Hello test_new_group!")
    test_begin()
    time_start()
    for i in range(iters):
        dist.new_group(list(range(size)))
    test_end(begin_size, iters)
    print("end test_new_group!")


def test_get_backend(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_get_backend function"""
    print("Hello test_get_backend!")
    test_begin()
    for i in range(warmup):
        dist.get_backend()
    time_start()
    for i in range(iters):
        dist.get_backend()
    test_end(begin_size, iters)
    print("end test_get_backend!")


def test_get_global_rank(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_get_global_rank function"""
    print("Hello test_get_global_rank!")
    test_begin()
    for i in range(warmup):
        dist.get_global_rank(dist.GroupMember.WORLD, rank)
    time_start()
    for i in range(iters):
        dist.get_global_rank(dist.GroupMember.WORLD, rank)
    test_end(begin_size, iters)
    print("end test_get_global_rank!")


def test_get_process_group_ranks(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_get_process_group_ranks function"""
    print("Hello test_get_process_group_ranks!")
    test_begin()
    for i in range(warmup):
        dist.get_process_group_ranks(dist.GroupMember.WORLD)
    time_start()
    for i in range(iters):
        dist.get_process_group_ranks(dist.GroupMember.WORLD)
    test_end(begin_size, iters)
    print("end test_get_process_group_ranks!")


def test_get_group_rank(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_get_group_rank function"""
    print("Hello test_get_group_rank!")
    test_begin()
    for i in range(warmup):
        dist.get_group_rank(dist.GroupMember.WORLD, rank)
    time_start()
    for i in range(iters):
        dist.get_group_rank(dist.GroupMember.WORLD, rank)
    test_end(begin_size, iters)
    print("end test_get_group_rank!")


@profiler_decorator
def test_all_to_all_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the test_all_to_all_case function"""
    for i in range(steps):
        sum_output_handle = dist.all_to_all(input1, input2, async_op=ASYNC_OP)


def test_all_to_all_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """the test_all_to_all_inner function"""
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    input_tensors=[]
    output_tensors=[]
    for i in range(size):
        input_tensors.append(input_tensor)
        output_tensors.append(output_tensor)
    test_all_to_all_case(0, input1=output_tensors, input2=input_tensors, op=op, steps=warmup)
    
    time_start()
    test_all_to_all_case(profling, input1=output_tensors, input2=input_tensors, op=op, steps=iters)
    test_end(data_size, iters)


def test_all_to_all(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_all_to_all function"""
    print("Hello test_all_to_all!")
    while begin_size <= end_size:
        test_all_to_all_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_to_all!")


@profiler_decorator
def test_all_to_all_single_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the test_all_to_all_single_case function"""
    for i in range(steps):
        sum_output_handle = dist.all_to_all_single(input1, input2, async_op=ASYNC_OP)


def test_all_to_all_single_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    test_all_to_all_single_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    test_all_to_all_single_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_all_to_all_single(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_all_to_all_single function"""
    print("Hello test_all_to_all_single!")
    while begin_size <= end_size:
        test_all_to_all_single_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_to_all_single!")


@profiler_decorator
def test_isend_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the test_isend_case function"""
    for i in range(steps):
        if rank % 2 == 0:
            handle = dist.isend(input1, (rank + 1) % size)
        else:
            handle = dist.irecv(input2, src=rank - 1)


def test_isend_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    test_isend_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    test_isend_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_isend(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_isend function"""
    print("Hello test_isend!")
    while begin_size <= end_size:
        test_isend_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_isend!")


@profiler_decorator
def test_irecv_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the test_irecv_case function"""
    for i in range(steps):
        if rank % 2 == 0:
            handle = dist.irecv(input1, src=(rank + 1) % size)
        else:
            handle = dist.isend(input2, rank - 1)


def test_irecv_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    test_irecv_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    test_irecv_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_irecv(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_irecv function"""
    print("Hello test_irecv!")
    while begin_size <= end_size:
        test_irecv_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_irecv!")


@profiler_decorator
def test_send_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the test_send_case function"""
    for i in range(steps):
        if rank % 2 == 0:
            handle = dist.send(input1, (rank + 1) % size)
        else:
            handle = dist.recv(input2, src=rank - 1)


def test_send_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    test_send_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    test_send_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_send(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_send function"""
    print("Hello test_send!")
    while begin_size <= end_size:
        test_send_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_send!")


@profiler_decorator
def test_recv_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the test_recv_case function"""
    for i in range(steps):
        if rank % 2 == 0:
            handle = dist.recv(input1, src=(rank + 1) % size)
        else:
            handle = dist.send(input2, rank - 1)


def test_recv_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    test_recv_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    test_recv_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_recv(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_recv function"""
    print("Hello test_recv!")
    while begin_size <= end_size:
        test_recv_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_recv!")

def test_barrier(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_barrier function"""
    print("Hello test_barrier!")
    test_begin()
    for i in range(warmup):
        dist.barrier(async_op=ASYNC_OP)
    time_start()
    for i in range(iters):
        dist.barrier(async_op=ASYNC_OP)
    test_end(begin_size, iters)
    print("end test_barrier!")


@profiler_decorator
def broadcast_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the broadcast_case function"""
    for i in range(steps):
        sum_output_handle = dist.broadcast(input1, src=0, async_op=ASYNC_OP)


def test_broadcast_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    broadcast_case(0, input1=input_tensor, op=op, steps=warmup)
    
    time_start()
    broadcast_case(profling, input1=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_broadcast(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_broadcast function"""
    print("Hello test_broadcast!")
    while begin_size <= end_size:
        test_broadcast_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_broadcast!")


@profiler_decorator
def reduce_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the reduce_case function"""
    for i in range(steps):
        sum_output_handle = dist.reduce(input1, dst=0, async_op=ASYNC_OP)


def test_reduce_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    reduce_case(0, input1=input_tensor, op=op, steps=warmup)
    
    time_start()
    reduce_case(profling, input1=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_reduce(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_reduce function"""
    print("Hello test_reduce!")
    while begin_size <= end_size:
        test_reduce_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_reduce!")


def test_P2POp(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_P2POp function"""
    print("Hello test_P2POp!")
    test_begin()
    for i in range(warmup):
        send_tensor = torch.tensor(0.0, dtype=np.float32)
        send_op = dist.P2POp("isend", send_tensor, (rank + 1) % 2)
    time_start()
    for i in range(iters):
        send_op = dist.P2POp("isend", send_tensor, (rank + 1) % 2)
    test_end(begin_size, iters)
    print("end test_P2POp!")


@profiler_decorator
def batch_isend_irecv_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the batch_isend_irecv_case function"""
    for i in range(steps):
        sum_output_handle = dist.batch_isend_irecv(input1)


def test_batch_isend_irecv_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu()
    send_op=None
    recv_op=None
    if rank % 2 == 0:
        send_op = dist.P2POp(dist.isend, input_tensor, (rank + 1) % size)
        recv_op = dist.P2POp(dist.irecv, output_tensor, (rank + 1) % size)
    else:
        send_op = dist.P2POp(dist.isend, input_tensor, (rank - 1))
        recv_op = dist.P2POp(dist.irecv, output_tensor, (rank - 1))

    p2p_op_list = [send_op, recv_op]
    batch_isend_irecv_case(0, input1=p2p_op_list, op=op, steps=warmup)
    
    time_start()
    batch_isend_irecv_case(profling, input1=p2p_op_list, op=op, steps=iters)
    test_end(data_size, iters)


def test_batch_isend_irecv(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_batch_isend_irecv function"""
    print("Hello test_batch_isend_irecv!")
    while begin_size <= end_size:
        test_batch_isend_irecv_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_batch_isend_irecv!")


@profiler_decorator
def gather_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the gather_case function"""
    for i in range(steps):
        sum_output_handle = dist.gather(input1, input2, dst=0, async_op=ASYNC_OP)


def test_gather_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu()
    output_tensors = []
    if rank == 0:
        for _ in range(size):
            output_tensors.append(output_tensor)
    gather_case(0, input1=input_tensor, input2=output_tensors, op=op, steps=warmup)
    
    time_start()
    gather_case(profling, input1=input_tensor, input2=output_tensors, op=op, steps=iters)
    test_end(data_size, iters)


def test_gather(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_gather function"""
    print("Hello test_gather!")
    while begin_size <= end_size:
        test_gather_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_gather!")


@profiler_decorator
def scatter_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the scatter_case function"""
    for i in range(steps):
        sum_output_handle = dist.scatter(input1, input2, src=0, async_op=ASYNC_OP)


def test_scatter_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu()
    input_tensors = []
    if rank == 0:
        for _ in range(size):
            input_tensors.append(input_tensor)
    scatter_case(0, input1=output_tensor, input2=input_tensors, op=op, steps=warmup)
    
    time_start()
    scatter_case(profling, input1=output_tensor, input2=input_tensors, op=op, steps=iters)
    test_end(data_size, iters)


def test_scatter(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_scatter function"""
    print("Hello test_scatter!")
    while begin_size <= end_size:
        test_scatter_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_scatter!")


@profiler_decorator
def all_gather_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the all_gather_case function"""
    for i in range(steps):
        sum_output_handle = dist.all_gather(input1, input2, async_op=ASYNC_OP)


def test_all_gather_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu()
    output_tensors = []
    for _ in range(size):
        output_tensors.append(output_tensor)
    all_gather_case(0, input1=output_tensors, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    all_gather_case(profling, input1=output_tensors, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_all_gather(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_all_gather function"""
    print("Hello test_all_gather!")
    while begin_size <= end_size:
        test_all_gather_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_gather!")


@profiler_decorator
def reduce_scatter_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    """the reduce_scatter_case function"""
    for i in range(steps):
        sum_output_handle = dist.reduce_scatter(input1, input2, op=op, async_op=ASYNC_OP)


def test_reduce_scatter_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    op = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu()
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu()
    input_tensors = []
    for _ in range(size):
        input_tensors.append(input_tensor)
    reduce_scatter_case(0, input1=output_tensor, input2=input_tensors, op=op, steps=warmup)
    
    time_start()
    reduce_scatter_case(profling, input1=output_tensor, input2=input_tensors, op=op, steps=iters)
    test_end(data_size, iters)


def test_reduce_scatter(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_reduce_scatter function"""
    print("Hello test_reduce_scatter!")
    while begin_size <= end_size:
        test_reduce_scatter_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_reduce_scatter!")


def test_all_gather_object(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_all_gather_object function"""
    print("Hello test_all_gather_object!")
    test_begin()
    obj = str(rank)
    object_gather_list = []
    for _ in range(size):
        object_gather_list.append(None)
    for i in range(warmup):
        dist.all_gather_object(object_gather_list, obj)
    time_start()
    for i in range(iters):
        dist.all_gather_object(object_gather_list, obj)
    test_end(begin_size, iters)
    print("end test_all_gather_object!")


def test_broadcast_object_list(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_broadcast_object_list function"""
    print("Hello test_broadcast_object_list!")
    test_begin()
    object_list = []
    for i in range(size):
        if rank != 0:
            object_list.append(None)
        else:
            object_list.append(str(i))
    for i in range(warmup):
        dist.broadcast_object_list(object_list)
    time_start()
    for i in range(iters):
        dist.broadcast_object_list(object_list)
    test_end(begin_size, iters)
    print("end test_broadcast_object_list!")


def test_gather_object(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_gather_object function"""
    print("Hello test_gather_object!")
    test_begin()
    obj = str(rank)
    object_gather_list = []
    if rank == 0:
        for _ in range(size):
            object_gather_list.append(None)
    for i in range(warmup):
        dist.gather_object(obj, object_gather_list)
    time_start()
    for i in range(iters):
        dist.gather_object(obj, object_gather_list)
    test_end(begin_size, iters)
    print("end test_gather_object!")


def test_scatter_object_list(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    """the test_scatter_object_list function"""
    print("Hello test_scatter_object_list!")
    test_begin()
    scatter_object_input_list = []
    scatter_object_output_list = [None]
    for i in range(size):
        if rank != 0:
            scatter_object_input_list.append(None)
        else:
            scatter_object_input_list.append(str(i))
    for i in range(warmup):
        dist.scatter_object_list(scatter_object_output_list, scatter_object_input_list)
    time_start()
    for i in range(iters):
        dist.scatter_object_list(scatter_object_output_list, scatter_object_input_list)
    test_end(begin_size, iters)
    print("end test_scatter_object_list!")
