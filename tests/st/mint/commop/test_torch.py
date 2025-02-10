import torch
import torch_npu
import os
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

def profiler_decorator(func):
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
    for i in range(steps):
        sum_output_handle = dist.all_reduce(input1, op=op, async_op=ASYNC_OP)

def test_all_reduce_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    dtype = get_dtype(data_type, data_size)
    op_ = get_op(op)
    #prepare input 
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu() / 1000

    all_reduce_case(0, input1=input_tensor, op=op_, steps=warmup)
    torch.npu.synchronize()

    start_time = time.time()

    all_reduce_case(profling, input1=input_tensor, op=op_, steps=iters)
    torch.npu.synchronize()
    end_time = time.time()

    execution_time = 1000 * 1000 * (end_time - start_time) / iters
    print_result(data_size, execution_time)


def test_all_reduce(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    print("Hello test_all_reduce!")
    while begin_size <= end_size:
        test_all_reduce_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_reduce!")

@profiler_decorator
def all_gather_into_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    for i in range(steps):
        sum_output_handle = dist.all_gather_into_tensor(input1, input2, async_op=ASYNC_OP)

def test_all_gather_into_tensor_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    dtype = get_dtype(data_type, data_size)
    op_ = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(ranks * data_size // dtype().itemsize)).astype(dtype)).npu() / 1000
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu() / 1000

    all_gather_into_tensor_case(0, input1=output_tensor, input2=input_tensor, op=op_, steps=warmup)
    torch.npu.synchronize()

    start_time = time.time()

    all_gather_into_tensor_case(profling, input1=output_tensor, input2=input_tensor, op=op_, steps=iters)
    torch.npu.synchronize()
    end_time = time.time()

    execution_time = 1000 * 1000 * (end_time - start_time) / iters
    print_result(data_size, execution_time)


def test_all_gather_into_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    print("Hello test_all_gather_into_tensor!")
    while begin_size <= end_size:
        test_all_gather_into_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_gather_into_tensor!")

@profiler_decorator
def reduce_scatter_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    for i in range(steps):
        sum_output_handle = dist.reduce_scatter_tensor(input1, input2, op=op, async_op=ASYNC_OP)

def test_reduce_scatter_tensor_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    dtype = get_dtype(data_type, data_size)
    op_ = get_op(op)
    #prepare input 
    output_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)).npu() / 1000
    input_tensor = torch.tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)).npu() / 1000

    reduce_scatter_tensor_case(0, input1=output_tensor, input2=input_tensor, op=op_, steps=warmup)
    torch.npu.synchronize()

    start_time = time.time()

    reduce_scatter_tensor_case(profling, input1=output_tensor, input2=input_tensor, op=op_, steps=iters)
    torch.npu.synchronize()
    end_time = time.time()

    execution_time = 1000 * 1000 * (end_time - start_time) / iters
    print_result(data_size, execution_time)


def test_reduce_scatter_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    print("Hello test_reduce_scatter_tensor!")
    while begin_size <= end_size:
        test_reduce_scatter_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_reduce_scatter_tensor!")

