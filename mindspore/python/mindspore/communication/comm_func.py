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

"""
Defines communication operators with functional form.
"""
from __future__ import absolute_import
import mindspore.ops.operations as P

from mindspore.common.tensor import Tensor
from mindspore._c_expression import Tensor as Tensor_
from mindspore.ops._primitive_cache import _get_cache_prim
from mindspore.communication.management import GlobalComm
from mindspore import _checkparam as validator
from mindspore.communication.management import get_group_rank_from_world_rank, get_group_size


__all__ = [
    'scatter_tensor',
    'all_to_all_single',
    'broadcast',
    'gather_into_tensor',
    'isend',
    'irecv',
    'barrier',
]


def scatter_tensor(tensor, src=0, group=GlobalComm.WORLD_COMM_GROUP):
    """
    Scatter tensor across the processes in the specified communication group.

    Note:
        Collect communication domain scatter operation interface.
        Distribute the tensors of the specified rank evenly to each rank.

    Args:
        tensor (Tensor): The input of scatter_tensor, with float16, float32 or float64 data type.
        src (int, optional): Specifies the rank of the process that send the tensor.
        group (str, optional): The communication group to work on.
            Default: "hccl_world_group" on Ascend, "nccl_world_group" on GPU.

    Returns:
        Tensor, the shape of output is :math:`(x_1/src_rank, x_2, ..., x_R)`.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore.communication import init
        >>> from mindspore.communication.comm_func import scatter_tensor
        >>> import numpy as np
        >>> # Launch 2 processes.
        >>>
        >>> init()
        >>> input = ms.Tensor(np.arange(8).reshape([4, 2]).astype(np.float32))
        >>> out = scatter_tensor(tensor=data, src=0)
        >>> print(out)
        # rank_0
        [[0. 1.]
         [2. 3.]]
        # rank_1
        [[4. 5.]
         [6. 7.]]
    """
    if not isinstance(tensor, (Tensor, Tensor_)):
        raise TypeError("For scatter_tensor, the input tensor must be tensor")
    if not isinstance(src, int):
        raise TypeError("For scatter_tensor, the src must be int")
    _src = get_group_rank_from_world_rank(src, group)
    _op = _get_cache_prim(P.CollectiveScatter)(_src, group)
    return _op(tensor)


def broadcast(tensor, src=0, group=GlobalComm.WORLD_COMM_GROUP):
    """
    Broadcasts the tensor to the whole group.

    Note:
        The tensors must have the same shape and format in all processes of the collection.

    Args:
        tensor (Tensor): The input of scatter_tensor
        src (int, optional): Source rank. Required in all processes except the one
                   that is sending the data.
        group (str, optional): The communication group to work on. Default: ``GlobalComm.WORLD_COMM_GROUP`` .

    Returns:
        Tensor, Tensor has the same shape of the input
        The contents depend on the data of the `src` device.

    Raises:
        TypeError: If src is not an integer or group is not a string.

    Supported Platforms:
        ``Ascend`` ``GPU``

    Examples:
        .. note::
            Before running the following examples, you need to configure the communication environment variables.

            For the Ascend devices, users need to prepare the rank table, set rank_id and device_id.
            Please see the `rank table Startup
            <https://www.mindspore.cn/tutorials/experts/en/master/parallel/rank_table.html>`_
            for more details.

            For the GPU devices, users need to prepare the host file and mpi, please see the `mpirun Startup
            <https://www.mindspore.cn/tutorials/experts/en/master/parallel/mpirun.html>`_ .

            For the CPU device, users need to write a dynamic cluster startup script, please see the `Dynamic Cluster
            Startup <https://www.mindspore.cn/tutorials/experts/en/master/parallel/dynamic_cluster.html>`_ .

            This example should be run with multiple devices.

        >>> import mindspore as ms
        >>> from mindspore import Tensor
        >>> from mindspore.communication import init
        >>> from mindspore.communication.comm_func import broadcast
        >>> import numpy as np
        >>> # Launch 2 processes.
        >>>
        >>> ms.set_context(mode=ms.GRAPH_MODE)
        >>> init()
        >>> data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
        >>> out = broadcast(tensor=data, src=0)
        [[0. 1. 2. 3.]
         [4. 5. 6. 7.]]

    Tutorial Examples:
        - `Distributed Set Communication Primitives - Broadcast
          <https://www.mindspore.cn/docs/en/master/api_python/samples/ops/communicate_ops.html#broadcast>`_

    """
    if not isinstance(tensor, (Tensor, Tensor_)):
        raise TypeError("For broadcast, the input tensor must be tensor")
    if not isinstance(src, int):
        raise TypeError("For broadcast, the src must be int")
    _src = get_group_rank_from_world_rank(src, group)
    _op = _get_cache_prim(P.Broadcast)(_src, group)
    return _op((tensor,))[0]


def gather_into_tensor(tensor, dst=0, group=GlobalComm.WORLD_COMM_GROUP):
    """
    Gathers tensors from the specified communication group.

    Note:
        Implement the gatherer operation interface.
        Combine all tensors of the rank in order of rank, and then send the results to the target rank.

    Args:
        tensor (Tensor): The shape of tensor is :math:`(x_1, x_2, ..., x_R)`.
        dst(int, optional): Specifies the rank of the process that receive the tensor.
        group (str, optional): The communication group to work on. Default: ``GlobalComm.WORLD_COMM_GROUP`` , which
            means ``"hccl_world_group"`` in Ascend, and ``"nccl_world_group"`` in GPU.

    Returns:
        Tensor, the shape of output is :math:`(\sum x_1, x_2, ..., x_R)`.

    Raises:
        TypeError: If `group` is not a str.
        ValueError: If the local rank id of the calling process in the group
                    is larger than the group's rank size.

    Supported Platforms:
        ``Ascend``

    Examples:
        .. note::
            Before running the following examples, you need to configure the communication environment variables.

            For the Ascend devices, users need to prepare the rank table, set rank_id and device_id.
            Please see the `rank table Startup
            <https://www.mindspore.cn/tutorials/experts/en/master/parallel/rank_table.html>`_
            for more details.

            For the GPU devices, users need to prepare the host file and mpi, please see the `mpirun Startup
            <https://www.mindspore.cn/tutorials/experts/en/master/parallel/mpirun.html>`_ .

            For the CPU device, users need to write a dynamic cluster startup script, please see the `Dynamic Cluster
            Startup <https://www.mindspore.cn/tutorials/experts/en/master/parallel/dynamic_cluster.html>`_ .

            This example should be run with 4 devices.

        >>> import numpy as np
        >>> import mindspore as ms
        >>> import mindspore.nn as nn
        >>> from mindspore.communication import init
        >>> from mindspore import Tensor
        >>> from mindspore.communication.comm_func import gather_into_tensor
        >>> # Launch 2 processes.
        >>>
        >>> ms.set_context(mode=ms.GRAPH_MODE)
        >>> init()
        >>> input = Tensor(np.arange(4).reshape([2, 2]).astype(np.float32))
        >>> output = gather_into_tensor(tensor=data, dst=0)
        >>> print(output)
        Process with rank 0: [[0. 1.],
                              [2. 3.],
                              [0. 1.],
                              [2. 3.]]
        Process with rank 1: [0]
    """
    if not isinstance(tensor, (Tensor, Tensor_)):
        raise TypeError("For gather_into_tensor, the input tensor must be tensor")
    if not isinstance(dst, int):
        raise TypeError("For gather_into_tensor, the dst must be int")
    _dst = get_group_rank_from_world_rank(dst, group)
    _op = _get_cache_prim(P.CollectiveGather)(_dst, group)
    return _op(tensor)


def barrier(group=GlobalComm.WORLD_COMM_GROUP):
    """
    Synchronizes all processes in the specified group.

    Note:
        After calling this collective operator,
        this process will be blocked until all other processes in the group call this operator.

    Args:
        group (str, optional): The communication group to work on.
            Default: "hccl_world_group" on Ascend, "nccl_world_group" on GPU.

    Examples:
        >>> from mindspore.communication import init
        >>> from mindspore.communication.comm_func import barrier
        >>> # Launch 4 processes.
        >>> init()
        >>> barrier()
    """
    _op = _get_cache_prim(P.Barrier)(group)
    return _op()


def _check_split_sizes_sequence(tensor, sequence):
    if len(sequence) == 0:
        raise TypeError(f"{sequence.__name__} can not be empty list.")
    element0 = sequence[0]
    for idx in range(1, len(sequence)):
        if not validator._check_binary_rel(sequence[idx], element0, validator.EQ):
            raise TypeError(f"{sequence.__name__} containing different elements is not supported yet. Elements must be the same.")
    if sum(sequence) != tensor.shape[0]:
        raise TypeError(f" The sum of {sequence.__name__} should equal to tensor.shape[0].")
    

def _check_compute_split_count(tensor, output_split_sizes, input_split_sizes, group):
    group_size = get_group_size(group)
    if output_split_sizes:
        _check_split_sizes_sequence(output_split_sizes)
        output_split_value = output_split_sizes[0]
    else:
        output_split_value = None
    if input_split_sizes:
        _check_split_sizes_sequence(input_split_sizes)
        input_split_value = input_split_sizes[0]
    else:
        input_split_value = None
    if input_split_value is None and output_split_value is None:
        return group_size
    elif input_split_value and output_split_value is None:
        return tensor.shape[0] // input_split_value
    elif input_split_value is None and output_split_value:
        return tensor.shape[0] // output_split_value
    else:
        if input_split_value != output_split_value:
            raise TypeError(f"input_split_value should equal to output_split_value.")
        return tensor.shape[0] // input_split_value


def all_to_all_single(tensor, output_split_sizes=None, input_split_sizes=None, group=GlobalComm.WORLD_COMM_GROUP):
    r"""
    all_to_all_single is a collective operation.

    all_to_all_single sends data from the all processes to the all processes in the specified group. It has three phases:

    - The prepare phase: the operand check input_split_sizes, output_split_sizes, and use them to compute split_count.
    - The scatter phase: On each process, the operand is split into split_count number of blocks along the
      dimention 0, and the blocks are scattered to all processes, e.g., the ith block is send to the ith process.
    - The gather phase: Each process concatenates the received blocks along the dimention 0.

    This operation cannot support uneven scatter yet, and this behavior from torch.distributed.all_to_all_single. So that
        the elements in input_split_sizes or output_split_sizes should be all the same, but torch.distributed.all_to_all_single
        does not need this restriction.

    Note:
        - This operator requires a full-mesh network topology, each device has the same vlan id, and the ip & mask are
            in the same subnet, please check the `details \
            <https://www.mindspore.cn/docs/en/master/api_python/samples/ops/communicate_ops.html#notes>`_.

    Args:
        tensor (Tensor): The shape of tensor is :math:`(x_1, x_2, ..., x_R)`.
        output_split_sizes (Tuple[int], optional): Output split sizes for dim 0. This operation cannot support uneven scatter yet,
            the elements should be all the same. Default: ``None``.
        input_split_sizes (Tuple[int], optional): Input split sizes for dim 0. This operation cannot support uneven scatter yet,
            the elements should be all the same. Default: ``None``.
        group (str): The communication group to work on. Default: ``GlobalComm.WORLD_COMM_GROUP`` .

    Outputs:
        Tensor. If the shape of input tensor is :math:`(x_1, x_2, ..., x_R)`, then the shape of output tensor is
        :math:`(y_1, x_2, ..., x_R)`, where:

    Raises:
        TypeError: If group is not a string.

    Supported Platforms:
        ``Ascend``

    Examples:
        .. note::
            Before running the following examples, you need to configure the communication environment variables.

            For the Ascend devices, users need to prepare the rank table, set rank_id and device_id.
            Please see the `rank table Startup
            <https://www.mindspore.cn/tutorials/experts/en/master/parallel/rank_table.html>`_
            for more details.

            For the GPU devices, users need to prepare the host file and mpi, please see the `mpirun Startup
            <https://www.mindspore.cn/tutorials/experts/en/master/parallel/mpirun.html>`_ .

            For the CPU device, users need to write a dynamic cluster startup script, please see the `Dynamic Cluster
            Startup <https://www.mindspore.cn/tutorials/experts/en/master/parallel/dynamic_cluster.html>`_ .

            This example should be run with 8 devices.

        >>> import os
        >>> import mindspore as ms
        >>> from mindspore import Tensor
        >>> from mindspore.communication import init
        >>> from mindspore.communication.comm_func import all_to_all_single
        >>> import numpy as np

        >>> ms.set_context(mode=ms.GRAPH_MODE)
        >>> init()
        >>> net = Net()
        >>> rank_id = int(os.getenv("RANK_ID"))
        >>> data = ms.Tensor(np.arange(8).reshape([4, 2]).astype(np.float32)) + 8 * rank_id
        # Launch 2 processes.
        >>> out = all_to_all_single(tensor=data)
        >>> print(out)
        # Rank 0:
        [[ 0.  1.]
         [ 2.  3.]
         [16. 17.]
         [18. 19.]]

        # Rank 1:
        [[ 4.  5.]
         [ 6.  7.]
         [20. 21.]
         [22. 23.]]

        # Launch 4 processes.
        >>> input_split_sizes = [1, 1, 1, 1]
        >>> out = all_to_all_single(tensor=data, input_split_sizes=input_split_sizes)
        >>> print(out)
    Tutorial Examples:
        - `Distributed Set Communication Primitives - AlltoAll
          <https://www.mindspore.cn/docs/en/master/api_python/samples/ops/communicate_ops.html#alltoall>`_

    """
    _split_count = _check_compute_split_count(tensor, output_split_sizes, input_split_sizes, group)
    _split_dim = 0
    _concat_dim = 0
    _op = _get_cache_prim(P.AlltoAll)(_split_count, _split_dim, _concat_dim)
    return _op(tensor)


def isend(tensor, dst=0, group=GlobalComm.WORLD_COMM_GROUP, tag=0):
    """
    Send tensors to the specified dest_rank.

    Note:
        Send and Receive must be used in combination and have same sr_tag.
        Send must be used between servers.

    Args:
        tensor (Tensor): The shape of tensor is :math:`(x_1, x_2, ..., x_R)`.
        dst (int): A required integer identifying the destination rank.
        group (str): The communication group to work on. Default: "hccl_world_group/nccl_world_group".
        tag (int): A required integer identifying the send/recv message tag. The message will
            be received by the Receive op with the same "tag".

    Examples:
        >>> import mindspore.ops as ops
        >>> import mindspore.nn as nn
        >>> from mindspore.communication import init
        >>> from mindspore.communication.comm_func import send
        >>> from mindspore import Tensor
        >>> import numpy as np
        >>>
        >>> init()
        >>> input_ = Tensor(np.ones([2, 8]).astype(np.float32))
        >>> isend(input_, 0)
    """
    if not isinstance(tensor, (Tensor, Tensor_)):
        raise TypeError("For isend, the input tensor must be tensor")
    _dst = get_group_rank_from_world_rank(dst, group)
    _op = _get_cache_prim(P.Send)(tag, _dst, group, group)
    return _op(tensor)


def irecv(tensor, src=0, group=GlobalComm.WORLD_COMM_GROUP, tag=0):
    """
    receive tensors from src.

    Note:
        Send and Receive must be used in combination and have same sr_tag.
        Receive must be used between servers.

    Args:
        tensor (Tensor): The shape of tensor is :math:`(x_1, x_2, ..., x_R)`. The shape and dtype of this
            tensor is used to receive tensor.
        src (int): A required integer identifying the source rank.
        group (str, optional): The communication group to work on.
            Default: "hccl_world_group" on Ascend, "nccl_world_group" on GPU.
        tag (int): A required integer identifying the send/recv message tag. The message will
                      will be send by the Send op with the same "tag".

    Returns:
        Tensor, the shape of output is :math:`(\sum x_1, x_2, ..., x_R)`.

    Examples:
        >>> import mindspore.ops as ops
        >>> import mindspore.nn as nn
        >>> from mindspore.communication import init
        >>> from mindspore.communication.comm_func import receive
        >>> from mindspore import Tensor
        >>> import numpy as np
        >>>
        # Launch 2 processes.
        Process 0 send the following array to Process 1
        [[ 0.  1.]
         [ 2.  3.]]
        >>> init()
        >>> x = ms.Tensor(np.zeros([2, 2])) 
        # Process 1 receive tensor from Process 0.
        >>> out = irecv(x, src=0)
        >>> print(out)
        [[ 0.  1.]
         [ 2.  3.]]
    """

    _src = get_group_rank_from_world_rank(src, group)
    shape = tensor.shape
    dtype = tensor.dtype
    _op = _get_cache_prim(P.Receive)(tag, _src, shape, dtype, group, group)
    return _op(tensor)
