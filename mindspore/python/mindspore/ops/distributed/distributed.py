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
"""Communication management API"""
from mindspore.ops.primitive import constexpr
from mindspore.ops import ReduceOp
from mindspore.common.tensor import Tensor
from mindspore._c_expression import TensorPy as Tensor_
from mindspore._c_expression import CollectiveManager
from mindspore import log as logger
from mindspore.common.api import jit_class
from mindspore._c_expression import CommHandle as CommHandle_
from mindspore.ops.auto_generate.gen_ops_prim import (inner_comm_all_gather_op, dist_comm_all_gather_into_tensor_op,
                                                      inner_comm_reduce_scatter_op, dist_comm_reduce_scatter_tensor_op,
                                                      inner_comm_all_reduce_op, dist_comm_all_reduce_op)
from mindspore.communication import GlobalComm
from mindspore.runtime import synchronize

_GROPU_SIZE_CACHE = {}
_GROPU_RANK_CACHE = {}

@constexpr
def _get_group_size(group=GlobalComm.WORLD_COMM_GROUP):
    if not GlobalComm.INITED:
        # If 'LOCAL_RANK' env is not set, return 0 as default value.
        logger.info(f"You are invoking this interface without calling `init` method."
                    "Return 'RANK_SIZE' env value instead. If 'RANK_SIZE' is not set, return 1 as default value.")
        return int(os.getenv("RANK_SIZE", "1"))
    size = CollectiveManager.get_instance().get_group_size(group)
    return size

@constexpr
def _get_rank_helper(group=GlobalComm.WORLD_COMM_GROUP):
    if not GlobalComm.INITED:
        # If 'LOCAL_RANK' env is not set, return 0 as default value.
        logger.info(f"You are invoking this interface without calling `init` method."
                    "Return 'RANK_SIZE' env value instead. If 'RANK_SIZE' is not set, return 1 as default value.")
        return int(os.getenv("RANK_SIZE", "1"))
    rank_id = CollectiveManager.get_instance().get_rank_id(group)
    return rank_id

def _get_cache_group_size(group=GlobalComm.WORLD_COMM_GROUP):
    """get cache group size."""
    global _GROPU_SIZE_CACHE
    if group not in _GROPU_SIZE_CACHE:
        _GROPU_SIZE_CACHE[group] = _get_group_size(group)
    group_size = _GROPU_SIZE_CACHE[group]
    return group_size


def _get_cache_group_rank(group=GlobalComm.WORLD_COMM_GROUP):
    """get cache rank id."""
    global _GROPU_RANK_CACHE
    if group not in _GROPU_RANK_CACHE:
        _GROPU_RANK_CACHE[group] = _get_rank_helper(group)
    group_rank = _GROPU_RANK_CACHE[group]
    return group_rank


@jit_class
class CommHandle(CommHandle_):
    r"""
    Usually, handles are created in C++during the execution of communication operators and returned to the Python
    layer. It will not be created directly in Python. Only in scenarios where graph patterns are compatible,
    handles will be created using Python.
    """

    def __init__(self, handle=None, exec_sync=False):
        super(CommHandle, self).__init__()
        self.handle = handle
        self.exec_sync = exec_sync


    def wait(self):
        r"""
        The wait for asynchronous handles will not take effect for handles created on the Python side.

        >>> import numpy as np
        >>> from mindspore.communication import init
        >>> from mindspore.communication.comm_func import all_reduce
        >>> from mindspore import Tensor
        >>>
        >>> init()
        >>> input_tensor = Tensor(np.ones([2, 8]).astype(np.float32))
        >>> output, handle = all_reduce(input_tensor, async_op=True)
        >>> handle.wait()
        >>> print(output)
        [[2. 2. 2. 2. 2. 2. 2. 2.]
         [2. 2. 2. 2. 2. 2. 2. 2.]]
        """
        if self.handle:
            self.handle.wait()
        if self.exec_sync:
            synchronize()


default_handle = CommHandle()


def _deal_comm_outputs(output, async_op, exec_sync=False):
    """
    deal with comm ops outputs.
    """
    if isinstance(output, tuple):
        if not async_op:
            output[1].wait()
            if exec_sync:
                synchronize()
            return (output[0], None)
        return (output[0], CommHandle(output[1], exec_sync))

    if not async_op:
        return (output, None)
    return (output, default_handle)


def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
    """
    Gathers tensors from the specified communication group and returns the tensor which is all gathered.

    Note:
        The tensors must have the same shape and format in all processes of the collection.

    Args:
        output_tensor (Tensor): The output tensor to be all gathered into tensor.If the number of devices
            in the group is N, then the shape of output tensor is :math:`(N*x_1, x_2, ..., x_R)`.
            this func will return Tuple(Tensor, CommHandle), if output_tensor is None. The output tensor is
            first value of tuple, otherwise return CommHandle.
        input_tensor (Tensor): The input tensor to be all gathered into tensor.
            The shape of tensor is :math:`(x_1, x_2, ..., x_R)`.
        group (str, optional): The communication group to work on. If ``None``, which means ``"hccl_world_group"`` in
            Ascend. Default: ``None``.
        async_op (bool, optional): Whether this operator should be an async operator. Default: ``False`` .

    Returns:
        Tuple(Tensor, CommHandle), if output_tensor is None. otherwise return CommHandle.
        CommHandle is an async work handle, if `async_op` is set to True.
        CommHandle will be None, when `async_op` is False.

    Raises:
        TypeError: If the type of the input_tensor or output_tensor parameter is not Tensor,
            `group` is not a str, or async_op is not bool.
        RuntimeError: If device target is invalid, or backend is invalid, or distributed initialization fails.

    Supported Platforms:
        ``Ascend``

    Examples:
        .. note::
            Before running the following examples, you need to configure the communication environment variables.

            For Ascend devices, it is recommended to use the msrun startup method
            without any third-party or configuration file dependencies.
            Please see the `msrun start up
            <https://www.mindspore.cn/tutorials/en/master/parallel/msrun_launcher.html>`_
            for more details.

            This example should be run with 2 devices.

        >>> import numpy as np
        >>> import mindspore as ms
        >>> from mindspore import ops
        >>> from mindspore.ops.distributed import init_process_group
        >>> from mindspore.ops.distributed import all_gather_into_tensor
        >>> from mindspore import Tensor
        >>>
        >>> ms.set_device(device_target="Ascend")
        >>> init_process_group()
        >>> input_tensor = Tensor(np.ones([2, 8]).astype(np.float32))
        >>> out_tensor = Tensor(np.zeros([4, 8]).astype(np.float32))
        >>> output = all_gather_into_tensor(out_tensor, input_tensor)
        >>> print(out_tensor)
        [[1. 1. 1. 1. 1. 1. 1. 1.]
         [1. 1. 1. 1. 1. 1. 1. 1.]
         [1. 1. 1. 1. 1. 1. 1. 1.]
         [1. 1. 1. 1. 1. 1. 1. 1.]]

    """
    if not isinstance(input_tensor, (Tensor, Tensor_)):
        raise TypeError("For all_gather_into_tensor, the input tensor must be tensor")
    if output_tensor is not None and not isinstance(output_tensor, (Tensor, Tensor_)):
        raise TypeError("For all_gather_into_tensor, the output tensor must be None or tensor")
    if group is None:
        group = GlobalComm.WORLD_COMM_GROUP
    if not isinstance(group, str):
        raise TypeError(
            "The argument 'group' must be type of string, "
            "but got 'group' type : {}.".format(type(group))
        )
    if not isinstance(async_op, bool):
        raise TypeError(
            f"The argument 'async_op' must be a bool, but got {type(async_op)}."
        )

    group_size = _get_cache_group_size(group)
    if output_tensor is not None:
        output = dist_comm_all_gather_into_tensor_op(
            output_tensor, input_tensor, group_size, group
        )
        _, handle = _deal_comm_outputs(output, async_op)
        return handle
    output = inner_comm_all_gather_op(input_tensor, group_size, group)
    return _deal_comm_outputs(output, async_op)


def reduce_scatter_tensor(output, input, op=ReduceOp.SUM, group=None, async_op=False):
    r"""
    Reduces and scatters tensors from the specified communication group and
    returns the tensor which is reduced and scattered.

    Note:
        The tensors must have the same shape and format in all processes of the collection.

    Args:
        output(Tensor): the output tensor has the same dtype as `input_x` with a shape of :math:`(N/rank\_size, *)`
        input(Tensor): The input tensor to be reduced and scattered, suppose it has a shape :math:`(N, *)`, where `*`
            means any number of additional dimensions. N must be divisible by rank_size.
            rank_size refers to the number of cards in the communication group.
        op (str, optional): Specifies an operation used for element-wise reductions,
            like SUM and MAX. Default: ``ReduceOp.SUM`` .
        group (str, optional): The communication group to work on. If ``None``, which means ``"hccl_world_group"`` in
            Ascend. Default: ``None``.
        async_op (bool, optional): Whether this operator should be an async operator. Default: ``False`` .

    Returns:
        CommHandle, CommHandle is an async work handle, if `async_op` is set to True.
        CommHandle will be None, when `async_op` is False.

    Raises:
        TypeError: If the type of the input and output parameter is not Tensor, any of `op` and `group` is not a str.
            async_op is not bool or 'op' is invalid.
        ValueError: If the first dimension of the input cannot be divided by the rank_size.
        RuntimeError: If device target is invalid, or backend is invalid, or distributed initialization fails.

    Supported Platforms:
        ``Ascend``

    Examples:
        .. note::
            Before running the following examples, you need to configure the communication environment variables.

            For Ascend devices, it is recommended to use the msrun startup method
            without any third-party or configuration file dependencies.
            Please see the `msrun start up
            <https://www.mindspore.cn/tutorials/en/master/parallel/msrun_launcher.html>`_
            for more details.

            This example should be run with 2 devices.

        >>> import mindspore as ms
        >>> from mindspore import Tensor
        >>> from mindspore.ops.distributed import init_process_group
        >>> from mindspore.ops.distributed import reduce_scatter_tensor
        >>> import numpy as np
        >>>
        >>> ms.set_device(device_target="Ascend")
        >>> init_process_group()
        >>> input_tensor = Tensor(np.ones([8, 8]).astype(np.float32))
        >>> output_tensor = Tensor(np.ones([4, 8]).astype(np.float32))
        >>> output = reduce_scatter_tensor(output_tensor ,input_tensor)
        >>> print(output_tensor)
        [[2. 2. 2. 2. 2. 2. 2. 2.]
         [2. 2. 2. 2. 2. 2. 2. 2.]
         [2. 2. 2. 2. 2. 2. 2. 2.]
         [2. 2. 2. 2. 2. 2. 2. 2.]]

    """

    if not isinstance(input, (Tensor, Tensor_)):
        raise TypeError("For reduce_scatter_tensor, the input tensor must be tensor")
    if output is not None and not isinstance(output, (Tensor, Tensor_)):
        raise TypeError("For reduce_scatter_tensor, the output tensor must be tensor")
    if not isinstance(op, str):
        raise TypeError("For reduce_scatter_tensor, the input op type must be str")
    if op not in ("sum", "prod", "min", "max"):
        raise TypeError(
            "For reduce_scatter_tensor, the input op value must be one of sum, prod, min, max"
        )
    if group is None:
        group = GlobalComm.WORLD_COMM_GROUP
    if not isinstance(group, str):
        raise TypeError(
            "The argument 'group' must be type of string, "
            "but got 'group' type : {}.".format(type(group))
        )
    if not isinstance(async_op, bool):
        raise TypeError(
            f"The argument 'async_op' must be a bool, but got {type(async_op)}."
        )
    rank_size = _get_cache_group_size(group)
    if output is not None:
        out = dist_comm_reduce_scatter_tensor_op(output, input, rank_size, op, group)
        _, handle = _deal_comm_outputs(out, async_op)
        return handle
    out = inner_comm_reduce_scatter_op(input, rank_size, op, group)
    return _deal_comm_outputs(out, async_op)


def all_reduce(tensor, op=ReduceOp.SUM, group=None, async_op=False, inplace=True):
    """
    Reduce tensors across all devices in such a way that all deviceswill get the same final result,
    returns the tensor which is all reduced.

    Note:
        The tensors must have the same shape and format in all processes of the collection.

    Args:
        tensor (Tensor): The input and output tensor of collective. The shape of tensor is :math:`(x_1, x_2, ..., x_R)`.
            The function operates in-place.
        op (str, optional): Specifies an operation used for element-wise reductions, like sum, prod, max, and min.
            Default: ``ReduceOp.SUM`` .
        group (str, optional): The communication group to work on. If ``None``, which means ``"hccl_world_group"`` in
            Ascend. Default: ``None``.
        async_op (bool, optional): Whether this operator should be an async operator. Default: ``False`` .

    Returns:
        CommHandle, CommHandle is an async work handle, if `async_op` is set to True. CommHandle will be None,
        when `async_op` is False.

    Raises:
        TypeError: If the type of the first input parameter is not Tensor, or any of `op` and `group` is not a str,
                   `op` range is illegal or async_op is not bool.
        RuntimeError: If device target is invalid, or backend is invalid, or distributed initialization fails.

    Supported Platforms:
        ``Ascend`` ``CPU``

    Examples:
        .. note::
            Before running the following examples, you need to configure the communication environment variables.

            For Ascend devices, it is recommended to use the msrun startup method
            without any third-party or configuration file dependencies.
            Please see the `msrun start up
            <https://www.mindspore.cn/tutorials/en/master/parallel/msrun_launcher.html>`_
            for more details.

            This example should be run with 2 devices.

        >>> import numpy as np
        >>> from mindspore.mint.distributed import init_process_group
        >>> from mindspore.mint.distributed import all_reduce
        >>> from mindspore import Tensor
        >>>
        >>> init_process_group()
        >>> tensor = Tensor(np.ones([2, 8]).astype(np.float32))
        >>> output = all_reduce(tensor)
        >>> print(tensor)
        [[2. 2. 2. 2. 2. 2. 2. 2.]
         [2. 2. 2. 2. 2. 2. 2. 2.]]

    """
    if not isinstance(tensor, (Tensor, Tensor_)):
        raise TypeError("For all_reduce, the input tensor must be tensor")
    if not isinstance(op, str):
        raise TypeError("For all_reduce, the input op type must be str")
    if op not in ("sum", "prod", "min", "max"):
        raise TypeError(
            "For all_reduce, the input op value must be one of sum, prod, min, max"
        )

    if group is None:
        group = GlobalComm.WORLD_COMM_GROUP

    if not isinstance(group, str):
        raise TypeError(
            "The argument 'group' must be type of string, "
            "but got 'group' type : {}.".format(type(group))
        )
    if not isinstance(async_op, bool):
        raise TypeError(
            f"The argument 'async_op' must be a bool, but got {type(async_op)}."
        )

    if inplace is True:
        out = dist_comm_all_reduce_op(tensor, op, group)
        _, handle = _deal_comm_outputs(out, async_op)
        return handle
    out = inner_comm_all_reduce_op(tensor, op, group)
    return _deal_comm_outputs(out, async_op)
