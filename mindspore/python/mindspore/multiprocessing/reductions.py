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
""" multiprocessiong reduce and rebuild function """

import os
import multiprocessing
from multiprocessing import reduction
try:
    import multiprocessing.resource_sharer
except ImportError:
    pass
from mindspore import mint
from mindspore.common import Tensor
from mindspore.common import UntypedStorage
from mindspore._c_expression import StoragePy


def reduce_tensor(tensor):
    """ serialize tensor """
    if tensor._requires_grad and not tensor.is_leaf:  # pylint:disable=protected-access
        raise RuntimeError(
            "Tensor with requires grad or is leaf can not be reduced across process."
        )
    storage = tensor.untyped_storage()
    if storage.nbytes() == 0:
        metadata = (tensor.dtype, tensor.device, tensor._requires_grad,)  # pylint:disable=protected-access
        return (rebuild_tensor_empty, (type(tensor), metadata))
    metadata = (tensor.storage_offset(), tensor.shape, tensor.stride(), tensor._requires_grad,)  # pylint:disable=protected-access
    return (rebuild_tensor, (type(tensor), storage, metadata))

def rebuild_tensor(cls, storage, metadata):
    """ deserialize tensor """
    storage_offset, shape, stride, requires_grad = metadata
    t = _rebuild_tensor(storage, storage_offset, shape, stride)
    t._requires_grad = requires_grad # pylint:disable=protected-access
    return t

# TODO: tensor.set_()
def _rebuild_tensor(storage, storage_offset, shape, stride):
    """ deserialize tensor """
    # create a tensor with the correct dtype/device
    t = mint.empty((0,), dtype=storage.dtype, device=storage.device)
    return t.set_(storage, storage_offset, shape, stride)

def rebuild_tensor_empty(cls, metadata):
    dtype, device, requires_grad = metadata
    t = mint.empty((0,), dtype=dtype, device=device)
    t._requires_grad = requires_grad  # pylint:disable=protected-access
    return t

def reduce_storage(storage):
    """ serialize storage """
    fd, size, type_id, shape_vec = storage._share_fd_cpu_()  # pylint:disable=protected-access
    df = multiprocessing.reduction.DupFd(fd)
    metadata = (df, size, type_id, shape_vec)
    rebuild = rebuild_storage_fd
    return (rebuild, (type(storage),) + metadata)

def rebuild_storage_fd(cls, df, size, type_id, shape_vec):
    """ deserialize storage """
    fd = df.detach()
    try:
        storage = cls._new_shared_fd_cpu(fd, size, type_id, shape_vec)  # pylint:disable=protected-access
        return storage
    finally:
        os.close(fd)

def init_reductions():
    """ register serialize and deserialize method """
    reduction.register(StoragePy, reduce_storage)
    reduction.register(UntypedStorage, reduce_storage)
    reduction.register(Tensor, reduce_tensor)
