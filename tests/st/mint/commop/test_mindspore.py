from mindspore import Tensor
from mindspore.mint.distributed import init_process_group, all_reduce, reduce_scatter_tensor, all_gather_into_tensor
from mindspore.common.api import _pynative_executor
from mindspore import Profiler
from mindspore.profiler import ProfilerLevel
from common import print_result, get_dtype, PROFLING_LEVEL, ASYNC_OP
import mindspore as ms
import numpy as np
import time
import os
import psutil

PROFLING_LIST = {'level0': ProfilerLevel.Level0,
                'level1': ProfilerLevel.Level1,
                'level2': ProfilerLevel.Level2
                }

init_process_group()
result_path = "./mindspore_result"
#ms.set_context(pynative_synchronize=True)
#ms.runtime.set_cpu_affinity(True)

pid = os.getpid()
process = psutil.Process(pid)
host_start = 0
dev_start = 0
start_time = 0
host_end = 0
dev_end = 0

def test_begin():
    global host_start
    global dev_start
    memory_info = process.memory_info()
    host_start = memory_info.rss 
    dev_start = ms.runtime.max_memory_allocated()


def time_start():
    global start_time
    _pynative_executor.sync()
    start_time = time.time()


def test_end(data_size, iters):
    global host_start
    global dev_start
    global start_time
    ms.runtime.synchronize()
    #ms.runtime.launch_blocking()
    end_time = time.time()
    execution_time = 1000 * 1000 * (end_time - start_time) / iters
    dev_end = ms.runtime.max_memory_allocated()
    memory_info = process.memory_info()
    host_end = memory_info.rss
    print_result(data_size, execution_time, dev_end - dev_start, host_end - host_start)


def profiler_decorator(func):
    def wrapper(*args, **kwargs):
        if args[0] != 0:
            #print(f"start profling Calling {func.__name__} with args: {args}, {kwargs}")
            print(f"start profling Calling {func.__name__} with args: {args}")
            profile = Profiler(output_path=result_path, profiler_level=PROFLING_LIST.get(PROFLING_LEVEL, ProfilerLevel.Level0))
            func(*args, **kwargs)
            profile.analyse()
        else:
            func(*args, **kwargs)
        return
    return wrapper


@profiler_decorator
def all_reduce_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    for i in range(steps):
        sum_output_handle = all_reduce(input1, op=op, async_op=ASYNC_OP)


def test_all_reduce_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """

    test_begin()
    dtype = get_dtype(data_type, data_size)
    #prepare input 
    input_tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000

    all_reduce_case(0, input1=input_tensor, op=op, steps=warmup)
    
    time_start()
    all_reduce_case(profling, input1=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_all_reduce(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    print("Hello test_all_reduce!")
    while begin_size <= end_size:
        test_all_reduce_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_reduce!")


@profiler_decorator
def all_gather_into_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    for i in range(steps):
        sum_output_handle = all_gather_into_tensor(input1, input2, async_op=ASYNC_OP)


def test_all_gather_into_tensor_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    #prepare input 
    output_tensor = Tensor(np.random.random(size=int(ranks * data_size // dtype().itemsize)).astype(dtype)) / 1000
    input_tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000

    all_gather_into_tensor_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    all_gather_into_tensor_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_all_gather_into_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    print("Hello test_all_gather_into_tensor!")
    while begin_size <= end_size:
        test_all_gather_into_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_gather_into_tensor!")


@profiler_decorator
def reduce_scatter_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
    for i in range(steps):
        sum_output_handle = reduce_scatter_tensor(input1, input2, op=op, async_op=ASYNC_OP)


def test_reduce_scatter_tensor_inner(data_size, data_type, warmup, iters, profling, op, ranks):
    """
    Feature: test distributed op
    Description: test comm op in python native
    Expectation: success
    """
    test_begin()
    dtype = get_dtype(data_type, data_size)
    #prepare input 
    output_tensor = Tensor(np.random.random(size=int(data_size // dtype().itemsize // ranks)).astype(dtype)) / 1000
    input_tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000

    reduce_scatter_tensor_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
    
    time_start()
    reduce_scatter_tensor_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
    test_end(data_size, iters)


def test_reduce_scatter_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    print("Hello test_reduce_scatter_tensor!")
    while begin_size <= end_size:
        test_reduce_scatter_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_reduce_scatter_tensor!")
