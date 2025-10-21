# Copyright 2025 Huawei Technologies Co., Ltd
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

import multiprocessing
import os
import threading
from multiprocessing import reduction
from multiprocessing.util import register_after_fork
from typing import Union
try:
    import multiprocessing.resource_sharer
except ImportError:
    pass
from mindspore.common import Tensor
from mindspore.common import UntypedStorage
from mindspore._c_expression import StoragePy
from mindspore import mint


def reduce_tensor(tensor):
    print(f'*****reduce_tensor enter.', flush=True)
    if tensor._requires_grad and not tensor.is_leaf:
        raise RuntimeError(
            "Tensor with requires grad or is leaf can not be reduced across process."
        )
    storage = tensor.untyped_storage()
    metadata = (tensor.storage_offset(), tensor.shape, tensor.stride(), tensor._requires_grad,)

    print(f'*****reduce_tensor type(tensor):{type(tensor)}', flush=True)
    return (rebuild_tensor, (type(tensor), storage, metadata))

def rebuild_tensor(cls, storage, metadata):
    print(f'*****rebuild_tensor enter.', flush=True)
    # this is only for test
    # t = Tensor([1,2,3])
    # return t
    storage_offset, shape, stride, requires_grad = metadata
    t = _rebuild_tensor(storage, storage_offset, shape, stride)
    t._requires_grad = requires_grad
    return t

# TODO: tensor.set_()
def _rebuild_tensor(storage, storage_offset, shape, stride):
    # create a tensor with the correct dtype/device
    t = mint.empty((0,), dtype=storage.dtype, device=storage.device)
    return t.set_(storage, storage_offset, shape, stride)


def reduce_storage(storage):
    print(f'*****reduce_storage enter.', flush=True)
    if storage.size() == 0:
        return (rebuild_storage_empty, (type(storage),))
    else:
        fd, size, type_id, shape_vec = storage._share_fd_cpu_()
        print(f'*****reduce_storage fd:{fd}, size:{size}, type_id:{type_id}, shape_vec:{shape_vec}.', flush=True)
        df = multiprocessing.reduction.DupFd(fd)
        metadata = (df, size, type_id, shape_vec)
        rebuild = rebuild_storage_fd

    print(f'*****reduce_storage type(storage):{type(storage)}', flush=True)
    return (rebuild, (type(storage),) + metadata)


def rebuild_storage_empty(cls):
    return cls()

def rebuild_storage_fd(cls, df, size, type_id, shape_vec):
    print(f'*****rebuild_storage_fd enter.', flush=True)
    fd = df.detach()
    print(f'*****rebuild_storage_fd fd:{fd}, size:{size}, type_id:{type_id}, shape_vec:{shape_vec}.', flush=True)
    try:
        storage = cls._new_shared_fd_cpu(fd, size, type_id, shape_vec)
        if storage is not None:
            print(f'*****rebuild_storage_fd storage:{storage}, data_ptr:{storage.data_ptr()}', flush=True)
        else:
            print(f'*****rebuild_storage_fd storage:{storage}.', flush=True)
        return storage
    finally:
        os.close(fd)

def init_reductions():
    print(f'*****init_reductions enter.', flush=True)
    reduction.register(StoragePy, reduce_storage)
    reduction.register(UntypedStorage, reduce_storage)
    reduction.register(Tensor, reduce_tensor)
