from mindspore import Tensor
# from mindspore.mint.distributed import init_process_group
from mindspore import communication as comm
from mindspore.communication.comm_func import all_gather_into_tensor, all_reduce, all_to_all_single_with_output_shape, all_to_all_with_output_shape, barrier, batch_isend_irecv, broadcast, gather_into_tensor, irecv, isend, recv, send, reduce, P2POp, reduce_scatter_tensor, scatter_tensor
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

# init_process_group()
comm.init()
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


def test_all_gather_into_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def all_gather_into_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            sum_output_handle, _ = all_gather_into_tensor(input1, async_op=ASYNC_OP)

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

    print("Hello test_all_gather_into_tensor!")
    while begin_size <= end_size:
        test_all_gather_into_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_gather_into_tensor!")


def test_all_reduce(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def all_reduce_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            sum_output_handle, _ = all_reduce(input1, async_op=ASYNC_OP)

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

    print("Hello test_all_reduce!")
    while begin_size <= end_size:
        test_all_reduce_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_reduce!")


def test_all_to_all_single_with_output_shape(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def all_to_all_single_with_output_shape_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            sum_output_handle, _ = all_to_all_single_with_output_shape(input1.shape, input2, async_op=ASYNC_OP)

    def test_all_to_all_single_with_output_shape_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        input_tensor = Tensor(np.random.random(size=int(ranks * data_size // dtype().itemsize)).astype(dtype)) / 1000
        output_tensor = Tensor(np.random.random(size=int(ranks * data_size / dtype().itemsize)).astype(dtype)) / 1000
        
        all_to_all_single_with_output_shape_case(0, input1=output_tensor, input2=input_tensor, op=op, steps=warmup)
        
        time_start()
        all_to_all_single_with_output_shape_case(profling, input1=output_tensor, input2=input_tensor, op=op, steps=iters)
        test_end(data_size, iters)

    print("Hello test_all_to_all_single_with_output_shape!")
    while begin_size <= end_size:
        test_all_to_all_single_with_output_shape_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_to_all_single_with_output_shape!")


def test_all_to_all_with_output_shape(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def all_to_all_with_output_shape_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            sum_output_handle, _ = all_to_all_with_output_shape(input1, input2, async_op=ASYNC_OP)

    def test_all_to_all_with_output_shape_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        this_rank = comm.get_rank()
        tensor_size = int(ranks * data_size // dtype().itemsize)
        input_tensor = Tensor(np.random.random(size=tensor_size).astype(dtype)) / 1000 + this_rank
        input_tensor_split = input_tensor.split(tensor_size // ranks)
        print("len of input ", len(input_tensor_split))
        output_shapes = [(tensor_size, ) for _ in range(ranks)]
        print("output shape ", output_shapes)
        

        all_to_all_with_output_shape_case(0, input1=output_shapes, input2=input_tensor_split, op=op, steps=warmup)
        
        time_start()
        all_to_all_with_output_shape_case(profling, input1=output_shapes, input2=input_tensor_split, op=op, steps=iters)
        test_end(data_size, iters)

    print("Hello test_all_to_all_with_output_shape!")
    while begin_size <= end_size:
        test_all_to_all_with_output_shape_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_all_to_all_with_output_shape!")


def test_barrier(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def barrier_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            barrier()

    def test_barrier_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        barrier_case(0, steps=warmup)
        
        time_start()
        barrier_case(profling, steps=iters)
        test_end(data_size, iters)

    print("Hello test_barrier!")
    while begin_size <= end_size:
        test_barrier_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_barrier!")


def test_batch_isend_irecv(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def batch_isend_irecv_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            output = batch_isend_irecv(input1)

    def test_batch_isend_irecv_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        this_rank = comm.get_rank()
        world_size = comm.get_group_size()
        next_rank = (this_rank + 1) % world_size
        prev_rank = (this_rank + world_size - 1) % world_size
        send_tensor = Tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)) / 1000
        recv_tensor = Tensor(np.random.random(size=int(data_size // dtype().itemsize)).astype(dtype)) / 1000
        send_op = P2POp('isend', send_tensor, next_rank)
        recv_op = P2POp('irecv', recv_tensor, prev_rank)
        p2p_op_list = [send_op, recv_op]

        batch_isend_irecv_case(0, input1=p2p_op_list, steps=warmup)
        
        time_start()
        batch_isend_irecv_case(profling, input1=p2p_op_list, steps=iters)
        test_end(data_size, iters)

    print("Hello test_batch_isend_irecv!")
    while begin_size <= end_size:
        test_batch_isend_irecv_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_batch_isend_irecv!")


def test_broadcast(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def broadcast_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            output = broadcast(tensor=input1, src=0)

    def test_broadcast_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        broadcast_tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000
        broadcast_case(0, input1=broadcast_tensor, steps=warmup)
        
        time_start()
        broadcast_case(profling, input1=broadcast_tensor, steps=iters)
        test_end(data_size, iters)

    print("Hello test_broadcast!")
    while begin_size <= end_size:
        test_broadcast_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_broadcast!")


def test_gather_into_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def gather_into_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            output = gather_into_tensor(tensor=input1, dst=0)

    def test_gather_into_tensor_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        gather_tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000
        gather_into_tensor_case(0, input1=gather_tensor, steps=warmup)
        
        time_start()
        gather_into_tensor_case(profling, input1=gather_tensor, steps=iters)
        test_end(data_size, iters)

    print("Hello test_gather_into_tensor!")
    while begin_size <= end_size:
        test_gather_into_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_gather_into_tensor!")


def test_irecv(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def irecv_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        cur_rank = comm.get_rank()
        world_size = comm.get_group_size()
        for i in range(steps):
            if cur_rank < world_size / 2:
                isend(tensor=input1, dst=(cur_rank + (world_size // 2)))
            else:
                output, handle = irecv(tensor=input1, src=(cur_rank - (world_size // 2)))
                handle.wait()

    def test_irecv_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000
        irecv_case(0, input1=tensor, steps=warmup)
        
        time_start()
        irecv_case(profling, input1=tensor, steps=iters)
        test_end(data_size, iters)

    print("Hello test_irecv!")
    while begin_size <= end_size:
        test_irecv_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_irecv!")


def test_isend(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def isend_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        cur_rank = comm.get_rank()
        world_size = comm.get_group_size()
        for i in range(steps):
            if cur_rank < world_size / 2:
                isend(tensor=input1, dst=(cur_rank + (world_size // 2)))
            else:
                output, handle = irecv(tensor=input1, src=(cur_rank - (world_size // 2)))
                handle.wait()

    def test_isend_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000
        isend_case(0, input1=tensor, steps=warmup)
        
        time_start()
        isend_case(profling, input1=tensor, steps=iters)
        test_end(data_size, iters)

    print("Hello test_isend!")
    while begin_size <= end_size:
        test_isend_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_isend!")



def test_recv(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def recv_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        cur_rank = comm.get_rank()
        world_size = comm.get_group_size()
        for i in range(steps):
            if cur_rank < world_size / 2:
                send(tensor=input1, dst=(cur_rank + (world_size // 2)))
            else:
                output = recv(tensor=input1, src=(cur_rank - (world_size // 2)))

    def test_recv_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000
        recv_case(0, input1=tensor, steps=warmup)
        
        time_start()
        recv_case(profling, input1=tensor, steps=iters)
        test_end(data_size, iters)

    print("Hello test_recv!")
    while begin_size <= end_size:
        test_recv_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_recv!")


def test_send(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def send_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        cur_rank = comm.get_rank()
        world_size = comm.get_group_size()
        for i in range(steps):
            if cur_rank < world_size / 2:
                send(tensor=input1, dst=(cur_rank + (world_size // 2)))
            else:
                output = recv(tensor=input1, src=(cur_rank - (world_size // 2)))

    def test_send_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000
        send_case(0, input1=tensor, steps=warmup)
        
        time_start()
        send_case(profling, input1=tensor, steps=iters)
        test_end(data_size, iters)

    print("Hello test_send!")
    while begin_size <= end_size:
        test_send_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_send!")



def test_reduce(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def reduce_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            out = reduce(tensor=input1, dst=0)

    def test_reduce_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        tensor = Tensor(np.random.random(size=int(data_size / dtype().itemsize)).astype(dtype)) / 1000
        reduce_case(0, input1=tensor, steps=warmup)
        
        time_start()
        reduce_case(profling, input1=tensor, steps=iters)
        test_end(data_size, iters)

    print("Hello test_reduce!")
    while begin_size <= end_size:
        test_reduce_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_reduce!")


def test_reduce_scatter_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def reduce_scatter_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            out, _ = reduce_scatter_tensor(tensor=input1, async_op=ASYNC_OP)

    def test_reduce_scatter_tensor_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        world_size = comm.get_group_size()
        tensor = Tensor(np.random.random(size=[world_size, int(data_size / dtype().itemsize)]).astype(dtype)) / 1000
        reduce_scatter_tensor_case(0, input1=tensor, steps=warmup)
        
        time_start()
        reduce_scatter_tensor_case(profling, input1=tensor, steps=iters)
        test_end(data_size, iters)

    print("Hello test_reduce_scatter_tensor!")
    while begin_size <= end_size:
        test_reduce_scatter_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_reduce_scatter_tensor!")


def test_scatter_tensor(begin_size, end_size, data_type, warmup, iters, profling, op, ranks):
    @profiler_decorator
    def scatter_tensor_case(profiler, steps=1, op=None, input1=None, input2=None, input3=None):
        for i in range(steps):
            out = scatter_tensor(tensor=input1, src=0)

    def test_scatter_tensor_inner(data_size, data_type, warmup, iters, profling, op, ranks):
        """
        Feature: test distributed op
        Description: test comm op in python native
        Expectation: success
        """
        test_begin()
        dtype = get_dtype(data_type, data_size)
        #prepare input 
        world_size = comm.get_group_size()
        tensor = Tensor(np.random.random(size=[world_size, int(data_size / dtype().itemsize)]).astype(dtype)) / 1000
        scatter_tensor_case(0, input1=tensor, steps=warmup)
        
        time_start()
        scatter_tensor_case(profling, input1=tensor, steps=iters)
        test_end(data_size, iters)

    print("Hello test_scatter_tensor!")
    while begin_size <= end_size:
        test_scatter_tensor_inner(begin_size, data_type, warmup, iters, profling, op, ranks)
        begin_size = begin_size * 2
    print("end test_scatter_tensor!")