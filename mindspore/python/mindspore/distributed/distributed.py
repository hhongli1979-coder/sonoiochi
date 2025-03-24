# Copyright 2024 Huawei Technologies Co., Ltd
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
""" Distributed data parallel wrapper. """
import math
import numpy as np
from enum import Enum

from collections import defaultdict
from contextlib import contextmanager

import mindspore as ms
from mindspore.mint import nn
from mindspore import mint, Tensor
from mindspore.communication import GlobalComm
from mindspore.common import dtype as mstype
from mindspore.common.initializer import Zero
from mindspore.communication.comm_func import all_reduce
from mindspore.communication.management import get_group_size
from mindspore.parallel._utils import _is_in_data_parallel_mode
import logging


class BufferType(Enum):
    PARAM = 0
    GRAD = 1

MEM_ALIGN_SIZE = 512
ALIGN_BYTES = 32


class DistributedDataParallelPy(nn.Cell):
    """
    DistributedDataParallel wrapper. DistributedDataParallel allocates contiguous memory buffer for parameters
    and gradients.Parameters and gradients will be break up into bucekts which is the unit to conduct all-reduce/reduce-scatter
    communication among data parallel group.

    Args:
        module (nn.Cell): The module to be wrapped with DDP.
        process_group (str): Name of process_gropu, default to GlobalComm.WORLD_COMM_GROUP.
        bucket_size (int): Size of each bucket. For example, bucket_size = 2 means 2M.
        average_in_collective (bool): Whether to average gradients according to gropu size.
        enable_mem_align (bool): Whether to enable memory align.
    Returns:
        Model wrapped with DistributedDataParallel.
    """

    def __init__(
            self,
            module: nn.Cell,
            bucket_size: int = 25,
            average_in_collective: bool = True,
            enable_mem_align: bool = False,
            process_group: str = GlobalComm.WORLD_COMM_GROUP,
            find_unused_parameters=False
        ):
        super(DistributedDataParallelPy, self).__init__(auto_prefix=False)
        self.module = module
        self.bucket_size = bucket_size * 1024 * 1024
        self.average_in_collective = average_in_collective
        self.enable_mem_align = enable_mem_align
        self.process_group = process_group
        self.world_size = get_group_size(process_group) #if _is_in_data_parallel_mode() else 1

        self.find_unused_parameters = find_unused_parameters
        self.has_rebuilt_bucket = False
        #print("init ddp: ", flush=True)
        #logging.warning(f"init ddp {self.world_size}")

        if self.world_size > 1:
            self.param_to_buffer = {}
            self.grads_ = {}
            params = []
            for _, param in self.module.parameters_and_names():
                if param.requires_grad:
                    param.grad = None
                    param.main_grad = None
                    param.grad_accumulated = False
                    params.append(param)

            self.buffers = self.allocate_buffers_for_parameters(params, process_group=self.process_group)
            #for buffer in self.buffers:
            #    print("init buffer: ", buffer, flush=True)
            #    logging.warning(f"init buffer: {buffer}")
            self.register_hook_for_params()

    def should_rebuild_buckets(self):
        return (not self.find_unused_parameters) and (not self.has_rebuilt_bucket)

    def allocate_buffers_for_parameters(self, input_params, process_group):
        """ allocate buffers for parameters in different dtype group. """
        param_and_grad_dtype_to_params = defaultdict(list)
        # group all params by parameter's data type and their gradient's data type.
        for param in input_params:
            param_dtype = param.dtype
            grad_dtype = param.dtype
            param_and_grad_dtype_to_params[(param_dtype, grad_dtype)].append(param)
        buffers = []
        for (param_dtype, grad_dtype), params in param_and_grad_dtype_to_params.items():
            buffers.append(ParamAndGradBuffer(param_dtype=param_dtype, grad_dtype=grad_dtype, params=params,
                                              process_group=process_group, enable_mem_align=self.enable_mem_align,
                                              bucket_size=self.bucket_size, world_size=self.world_size))
            for param in params:
                self.param_to_buffer[param] = buffers[-1]

        return buffers

    def issue_grad_reduce(self):
        """ issue grad reduce for each buffer. """
        for buffer in self.buffers + self.expert_paralle_buffers:
            buffer.issue_grad_reduce()

    def final_grad_reduce(self):
        """ finalize grad reduce for each buffer. """
        if self.world_size > 1:
            for buffer in self.buffers:
                buffer.final_grad_reduce()

    def register_hook_for_params(self):
        """ register backward hook for each params. """
        for param in self.module.get_parameters():
            if param.requires_grad:
                param.register_hook(self._make_param_hook(param, self.param_to_buffer))

    def set_input_tensor(self, input_tensor):
        """ set input tensor for model"""
        self.module.set_input_tensor(input_tensor)

    def construct(self, *inputs, **inputs_dict):
        """ construct for DistributedDataParallel. """
        if self.world_size > 1 and self.should_rebuild_buckets():
            has_rebuild_buckets = False
            for buffer in self.buffers:
                has_rebuild_buckets = has_rebuild_buckets | buffer.rebuild_buckets()
                #print("rebuilt buffer: ", buffer, flush=True)
                #logging.warning(f"rebuilt buffer: {buffer}")
            if has_rebuild_buckets:
                #print("Reducer buckets have been rebuilt in this iteration.")
                #logging.warning("Reducer buckets have been rebuilt in this iteration.")
                self.has_rebuilt_bucket = True

        output = self.module.construct(*inputs, **inputs_dict)
        return output

    def zero_grad(self):
        """ reset buffers for the next train iteration. """
        if self.world_size > 1:
            for param in self.module.get_parameters():
                if param.requires_grad:
                    param.grad_accumulated = False
            for buffer in self.buffers:
                buffer.reset()

    def enable_sync(self, enable):
        """ enable grad buffer sync or not. """
        for buffer in self.buffers:
            buffer.sync_enabled = enable

    @contextmanager
    def no_sync(self):
        """ context manager helper function. """
        self.enable_sync(False)
        try:
            yield
        finally:
            self.enable_sync(True)

    def _make_param_hook(self, param, param_to_buffer ):
        """ make closure function as the param hook. """
        def param_hook(grad):
            buffer = param_to_buffer[param]
            if not param.grad_accumulated:
                param.main_grad.add_(grad)
            buffer.register_grad_ready(param)
            #print("in the hook, got:", param.name, grad, flush=True)
            #logging.warning(f"in the hook, got:{param.name} and grad {grad}")
            if self.should_rebuild_buckets():
                buffer.push_rebuilt_params(param)
            if param.grad is None:
                return ms.tensor(0, param.dtype)
            return param.grad

        return param_hook

def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    if numerator % denominator != 0:
        raise ValueError("{} is not divisible by {}".format(numerator, denominator))


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return the division value."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator

class Bucket:
    """
    Bucket to track a subset of parameters and gradients in the buffer. Bucket records the parameters
    whose gradient has already been computed. It also provide functionality to synchronize gradients among
    data parallel group when all parameters' graidents have been computed.

    Args:
        params (List(Parameters)): Parameters belongs to this bucket.
        param_data (Tensor): A section of buffers' parameter data, coressponding to parameters in this bucket.
        grad_data (Tensor): A section of buffers' gradient data, coressponding to parameters in this bucket.
        offset (int): Start index in the buffer.
        numel_unpadded (int): Number of unpadded elements in bucket.
        process_group (str): Data parallel group name.
        world_size (int): Data parallel group size.
        average_in_collective (bool): whether to average gradients among process_group
    """
    def __init__(
            self,
            params,
            param_data,
            grad_data,
            offset,
            numel_unpadded,
            process_group,
            world_size=1,
            average_in_collective=True
        ):
        self.is_reduce_issued = None

        self.params_list = params
        self.params = set(params)
        self.params_grad_ready = set()
        self.param_data = param_data
        self.grad_data = grad_data
        self.grad_data_numel = self.grad_data.numel()
        self.offset = offset
        self.numel_unpadded = numel_unpadded
        self.process_group = process_group
        self.world_size = world_size
        self.average_in_collective = average_in_collective
        self.grad_reducer = all_reduce if self.world_size > 1 else None
        self.reset()

    def inplace_reduce_dp(self, src):
        """ conduct all-reduce/reduce-scatter on src tensor and inplace update result into target. """
        self.communication_result, self.communication_handle = self.grad_reducer(src, 'sum', self.process_group, async_op=True)


    def reset(self):
        """ reset bucket for the next iteration. """
        self.params_grad_ready = set()
        self.is_reduce_issued = False
        self.communication_handle = None
        self.communication_result = None

    def issue_grad_reduce(self):
        """ issue grad reduce for the local grad data view. """
        if self.is_reduce_issued:
            raise RuntimeError('The bucket reduce is already issued')
        if self.world_size > 1:
            self.inplace_reduce_dp(self.grad_data)
        self.is_reduce_issued = True

    def final_grad_reduce(self):
        """ finalize grad reduce for the local grad data view. """
        # when using distributed optimizer, reduce-scatter will be conducted
        # on grad data, and only the section of grad_data which current dp rank
        # takes charge will be updated
        if self.world_size > 1:
            if not self.is_reduce_issued:
                raise RuntimeError(f"The bucket reduce has not been issued "
                                   f"with only {len(self.params_grad_ready)}/{len(self.params)} params ready")
            start_idx = 0
            end_idx = self.grad_data_numel
            target = self.grad_data[start_idx:end_idx]
            self.communication_handle.wait()
            target.copy_(self.communication_result)
            self.communication_result = None
            if self.average_in_collective:
                target.copy_(mint.div(target, self.world_size))

    def register_grad_ready(self, param):
        """ register grad ready and issue bucket grad reduce when the bucket is ready. """
        if param not in self.params:
            raise ValueError('The param to be registered is not in the bucket')
        if param in self.params_grad_ready:
            raise ValueError(f'The param {param} is already registered')
        self.params_grad_ready.add(param)
        if len(self.params_grad_ready) == len(self.params):
            self.issue_grad_reduce()

    def __repr__(self):
        return f"Bucket (offset={self.offset}, param_lens={len(self.params)})"

class ParamAndGradBuffer:
    """
    Allocate contiguous memory buffer for given parameters and corresponding gradients. Breaking
    up parameters and gradients buffer into small buckets, which is the unit for all-reduce/reduce-scatter
    communication during back-propagation.

    Args:
        ddp_config (DistributedDataParallelConfig): The DistributedDataParallelConfig object containing the ddp
            related configurations.
        param_dtype (mindspore.dtype): The parameters' datatype.
        grad_dtype (mindspore.dtype): The gradients' datatype.
        params (List(Parameters)): Parameters belongs to this buffer.
        process_group (str): Data parallel group name.
        bucket_size (int): Bucket size threshold used to partition bucekts.
    """
    # pylint: disable=W0613
    def __init__(
            self,
            param_dtype,
            grad_dtype,
            params,
            process_group,
            bucket_size,
            world_size,
            enable_mem_align=True,
            average_in_collective=True
        ):
        super(ParamAndGradBuffer, self).__init__()
        self.param_dtype = param_dtype
        self.grad_dtype = grad_dtype
        self.params = params
        self.process_group = process_group
        self.bucket_size = bucket_size
        self.world_size = world_size
        self.enable_mem_align = enable_mem_align
        self.average_in_collective = average_in_collective
        self.buckets = []
        self.param_index_map = {}
        self.param_to_bucket = {}
        self.sync_enabled = True

        shard_num = 1

        self.is_first_bucket = True
        self.first_bucket_size = 1024 * 1024
        self.rebuilt_params = []

        # helper func
        def _need_new_bucket(bucket_numel):
            if self.is_first_bucket:
                return self.first_bucket_size is not None and bucket_numel != 0 and bucket_numel * 4 >= self.first_bucket_size
            else:
                return bucket_size is not None and bucket_numel != 0 and bucket_numel * 4  >= bucket_size

        def _does_param_need_new_bucket(param):
            return getattr(param, 'shared_embedding', False) and False

        # mindspore operations need input tensor to be 512 byte aligned.
        # When allocating parameters' data in a contiguous memory,
        # each parameter should be allocated a 512 byte aligned memory.
        def _pad_param(numel):
            numel_in_bytes = numel * mstype.type_size_in_bytes(self.param_dtype)
            target = (
                (numel_in_bytes + MEM_ALIGN_SIZE + ALIGN_BYTES - 1) // MEM_ALIGN_SIZE
            ) * MEM_ALIGN_SIZE
            padding_in_bytes = target - numel_in_bytes
            padding_numel = divide(padding_in_bytes, mstype.type_size_in_bytes(self.param_dtype))
            return padding_numel

        # When using distributed optimizer, a bucket will be equally sharded to dp_world_size part.
        # Each shard will be passed to communication operations as input, the size of each shard also
        # need to be 512 byte aligned. Which means the whole bucket need to be 512 * dp_world_size byte aligned.
        def _pad_bucket(numel, bucket_align_size):
            numel_in_bytes = numel * mstype.type_size_in_bytes(self.param_dtype)
            if numel_in_bytes % bucket_align_size == 0:
                return 0, 0
            padding_target_in_bytes = math.ceil(
                numel_in_bytes / bucket_align_size
            ) * bucket_align_size - numel_in_bytes
            padding_target_numel = divide(padding_target_in_bytes, mstype.type_size_in_bytes(self.param_dtype))
            padding_in_bytes = padding_target_in_bytes - ALIGN_BYTES + 1 \
                if self.enable_mem_align else padding_target_in_bytes
            padding_tensor_numel = padding_in_bytes // mstype.type_size_in_bytes(self.param_dtype)
            return padding_target_numel, padding_tensor_numel

        bucket_align_size = shard_num * MEM_ALIGN_SIZE if self.enable_mem_align else shard_num

        def _build_bucket():
            self.is_first_bucket = False
            nonlocal last_bucket_numel, bucket_align_size, data_start_index, buckets_metadata, \
                bucket_start_index, bucket_params, bucket_id
            # when using distirubted optimizer, bucket needs to be 512 * dp_wold_size byte aligned.
            # Since parameters are 512 byte aligned when allocating memory, the padding size is natural
            # 512 byte aligned.
            padded_numel, padding_tensor_size = (0, 0)
            if padding_tensor_size > 0:
                param_data_list.append(ms.tensor(shape=(padding_tensor_size), dtype=self.param_dtype, init=Zero()))
            bucket_end_index = data_start_index + padded_numel
            buckets_metadata.append((bucket_start_index, bucket_end_index, padded_numel, bucket_params))
            data_start_index = bucket_end_index
            bucket_start_index = bucket_end_index
            bucket_id = bucket_id + 1
            bucket_params = []

        # get bucket partition metadata
        param_data_list = []
        buckets_metadata = []
        data_start_index = 0
        data_end_index = 0
        bucket_id = 0
        bucket_start_index = 0
        bucket_params = []
        for param in params:
            last_bucket_numel = data_start_index - bucket_start_index
            if _need_new_bucket(last_bucket_numel) or \
                (_does_param_need_new_bucket(param) and last_bucket_numel > 0):
                _build_bucket()

            data_end_index = data_start_index + param.numel()
            data_padded_numel =  0
            data_actual_end = data_end_index + data_padded_numel
            bucket_params.append(param)
            param_data_list.append(param)
            self.param_index_map[param] = (data_start_index, data_end_index, bucket_id)
            data_start_index = data_actual_end
            if _does_param_need_new_bucket(param):
                last_bucket_numel = data_start_index - bucket_start_index
                _build_bucket()

        last_bucket_numel = data_start_index - bucket_start_index
        # add bucket for the last few params which do not reach the bucket_size threshold
        if last_bucket_numel > 0:
            # add bucket for the last few params which do not reach the bucket_size threshold
            padded_numel, padding_tensor_size =  (0, 0)
            if padding_tensor_size > 0:
                param_data_list.append(ms.tensor(shape=(padding_tensor_size), dtype=self.param_dtype, init=Zero()))
            bucket_end_index = data_start_index + padded_numel
            buckets_metadata.append((bucket_start_index, bucket_end_index, padded_numel, bucket_params))
            data_start_index = bucket_end_index

        # allocate contiguous memory for parameters and gradients
        self.numel = data_start_index
        self.param_data = None

        self.grad_data = Tensor(shape=(self.numel), dtype=self.grad_dtype, init=Zero())
        self.numel_unpadded = 0

        # build bucket instance according to partition metadata
        for (bucket_start_index, bucket_end_index, padded_numel, bucket_params) in buckets_metadata:
            local_param_data = None
            if self.param_data is not None:
                local_param_data = self.param_data[bucket_start_index:bucket_end_index]
            local_grad_data = self.grad_data[bucket_start_index:bucket_end_index]
            self.numel_unpadded += bucket_end_index - bucket_start_index - padded_numel
            bucket = Bucket(params=bucket_params,
                            param_data=local_param_data,
                            grad_data=local_grad_data,
                            offset=bucket_start_index,
                            numel_unpadded=bucket_end_index - bucket_start_index - padded_numel,
                            process_group=self.process_group,
                            world_size=self.world_size,
                            average_in_collective=self.average_in_collective
                            )
            self.buckets.append(bucket)
            for param in bucket_params:
                self.param_to_bucket[param] = bucket

        for param in params:
            data_start_index, data_end_index, bucket_id = self.param_index_map[param]
            param.main_grad = self._get_buffer_slice(param.shape, data_start_index, BufferType.GRAD)

            param.grad = param.main_grad

    def push_rebuilt_params(self, param):
        self.rebuilt_params.append(param)

    def rebuild_buckets(self):
        if len(self.rebuilt_params) == 0:
            return False

        if len(self.rebuilt_params) != len(self.params):
            raise ValueError("rebuilt parameter tensors size is not same as rebuilt parameter indices size.")

        self.buckets = []
        self.param_index_map = {}
        self.param_to_bucket = {}
        self.is_first_bucket = True

        # helper func
        def _need_new_bucket(bucket_numel):
            if self.is_first_bucket:
                return self.first_bucket_size is not None and bucket_numel != 0 and bucket_numel * 4 >= self.first_bucket_size
            else:
                return self.bucket_size is not None and bucket_numel != 0 and bucket_numel * 4 >= self.bucket_size

        def _does_param_need_new_bucket(param):
            return getattr(param, 'shared_embedding', False) and False

        def _build_bucket():
            self.is_first_bucket = False
            nonlocal last_bucket_numel, data_start_index, buckets_metadata, \
                bucket_start_index, bucket_params, bucket_id
            # when using distirubted optimizer, bucket needs to be 512 * dp_wold_size byte aligned.
            # Since parameters are 512 byte aligned when allocating memory, the padding size is natural
            # 512 byte aligned.
            padded_numel, padding_tensor_size = (0, 0)
            if padding_tensor_size > 0:
                param_data_list.append(ms.tensor(shape=(padding_tensor_size), dtype=self.param_dtype, init=Zero()))
            bucket_end_index = data_start_index + padded_numel
            buckets_metadata.append((bucket_start_index, bucket_end_index, padded_numel, bucket_params))
            data_start_index = bucket_end_index
            bucket_start_index = bucket_end_index
            bucket_id = bucket_id + 1
            bucket_params = []

        # get bucket partition metadata
        param_data_list = []
        buckets_metadata = []
        data_start_index = 0
        data_end_index = 0
        bucket_id = 0
        bucket_start_index = 0
        bucket_params = []
        # for param in self.rebuilt_params:
        # for name in rebuilt_param_name:
        #     param = self.name_to_params[name]
        for param in self.rebuilt_params:
            last_bucket_numel = data_start_index - bucket_start_index
            if _need_new_bucket(last_bucket_numel) or \
                    (_does_param_need_new_bucket(param) and last_bucket_numel > 0):
                _build_bucket()

            data_end_index = data_start_index + param.numel()
            data_padded_numel = 0
            data_actual_end = data_end_index + data_padded_numel
            bucket_params.append(param)
            param_data_list.append(param)
            self.param_index_map[param] = (data_start_index, data_end_index, bucket_id)
            data_start_index = data_actual_end
            if _does_param_need_new_bucket(param):
                last_bucket_numel = data_start_index - bucket_start_index
                _build_bucket()

        last_bucket_numel = data_start_index - bucket_start_index
        # add bucket for the last few params which do not reach the bucket_size threshold
        if last_bucket_numel > 0:
            # add bucket for the last few params which do not reach the bucket_size threshold
            padded_numel, padding_tensor_size = (0, 0)
            if padding_tensor_size > 0:
                param_data_list.append(ms.tensor(shape=(padding_tensor_size), dtype=self.param_dtype, init=Zero()))
            bucket_end_index = data_start_index + padded_numel
            buckets_metadata.append((bucket_start_index, bucket_end_index, padded_numel, bucket_params))
            data_start_index = bucket_end_index

        # allocate contiguous memory for parameters and gradients
        self.numel = data_start_index
        self.param_data = None

        self.grad_data = Tensor(shape=(self.numel), dtype=self.grad_dtype, init=Zero())
        self.numel_unpadded = 0

        # build bucket instance according to partition metadata
        for (bucket_start_index, bucket_end_index, padded_numel, bucket_params) in buckets_metadata:
            local_param_data = None
            if self.param_data is not None:
                local_param_data = self.param_data[bucket_start_index:bucket_end_index]
            local_grad_data = self.grad_data[bucket_start_index:bucket_end_index]
            self.numel_unpadded += bucket_end_index - bucket_start_index - padded_numel
            bucket = Bucket(params=bucket_params,
                            param_data=local_param_data,
                            grad_data=local_grad_data,
                            offset=bucket_start_index,
                            numel_unpadded=bucket_end_index - bucket_start_index - padded_numel,
                            process_group=self.process_group,
                            world_size=self.world_size,
                            average_in_collective=self.average_in_collective
                            )

            self.buckets.append(bucket)
            for param in bucket_params:
                self.param_to_bucket[param] = bucket

        for param in self.rebuilt_params:
            data_start_index, data_end_index, bucket_id = self.param_index_map[param]
            param.main_grad = self._get_buffer_slice(param.shape, data_start_index, BufferType.GRAD)

            param.grad = param.main_grad
        

        return True



    def _get_buffer_slice(self, shape, start_index, buffer_type):
        """ get the buffer view with the same shape """
        end_index = start_index + int(np.prod(shape))
        if start_index < 0 or end_index > self.numel:
            raise ValueError("index out of range")
        if buffer_type == BufferType.PARAM:
            if self.param_data is None:
                raise ValueError("param_data can not be None")
            buffer_tensor = self.param_data[start_index:end_index]
        elif buffer_type == BufferType.GRAD:
            buffer_tensor = self.grad_data[start_index:end_index]
        else:
            raise TypeError("Invalid buffer type for _get_buffer_slice.")
        buffer_tensor = buffer_tensor.view(shape)

        return buffer_tensor

    def reset(self):
        """ reset buffer for the next iteration. """
        self.grad_data.zero_()
        for bucket in self.buckets:
            bucket.reset()
        self.sync_enabled = True

    def issue_grad_reduce(self):
        """ issue grad reduce for each bucket. """
        for bucket in self.buckets:
            bucket.issue_grad_reduce()

    def final_grad_reduce(self):
        """ finalize grad reduce for each bucket """
        for bucket in self.buckets:
            bucket.final_grad_reduce()

    def register_grad_ready(self, param):
        """ register ready grad in its buckets """
        if self.sync_enabled:
            bucket = self.param_to_bucket[param]
            bucket.register_grad_ready(param)

    def __repr__(self):
        param_index_with_name = {param.name: index for (param, index) in self.param_index_map.items()}
        return f"Buffer has buckets: \n {self.buckets} \n and param_index_map: \n {param_index_with_name}"


__all__ = ['DistributedDataParallelPy', 'Bucket', 'ParamAndGradBuffer']
