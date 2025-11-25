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

"""
Defines one-sided communication operators base on symmetric memory with functional form.
"""
from mindspore.communication import GlobalComm
from mindspore.communication.management import get_process_group_ranks
from mindspore.common.tensor import Tensor
from mindspore.ops.primitive import _primexpr
from mindspore.ops.auto_generate.gen_ops_prim import (create_symmetric_memory_op, put_mem_op,
                                                      get_mem_op, signal_op_op,
                                                      put_mem_signal_op, signal_wait_until_op)
from mindspore._c_expression.typing import Type
import mindspore as ms

__all__ = [
    'create_symmetric_memory',
    'put_mem',
    'get_mem',
    'signal_op',
    'put_mem_signal',
    'signal_wait_until'
]


_GROPU_SIZE_CACHE = {}
_GROPU_RANK_CACHE = {}



@_primexpr
def _check_all_tensor_same_dtype(*tensor_lists):
    """check all the input tensor has same dtype"""
    consistent_dtype = None
    for list_ in tensor_lists:
        if not isinstance(list_, (list, tuple)):
            list_ = [list_]
        for tensor_ in list_:
            if not isinstance(tensor_, Tensor):
                continue

            dtype = tensor_.dtype
            if consistent_dtype is None:
                consistent_dtype = dtype
            else:
                if dtype != consistent_dtype:
                    raise TypeError("all_to_all input dtype must be the same, "
                                    f"but got {consistent_dtype} and {dtype}.")



def create_symmetric_memory(shape, dtype, group=GlobalComm.WORLD_COMM_GROUP):
    """
    Create a tensor with specified shape and dtype base on symmetric memory, which can be used to
    perform the one-sided communication op or be used as a regular Tensor.

    Note:
        The tensor created by this op is shared by all the ranks in the same group, which means
        a device memory segment with the same size and dtype will be allocated in each ranks.
        Only support create symmetric memory in world group now.
        This op should be called synchronously in each rank of the group.

    Args:
        shape (tuple): The shape of tensor is :math:`(x_1, x_2, ..., x_R)`. 
        dtype (mindspore.dtype): The dtype of tensor.
        group (str, optional): The communication group to work on.
            Default: "hccl_world_group" on Ascend.

    Raises:
        TypeError: `shape` is not a tuple, `dtype` is not a mindspore.dtype, or `group` is not a str.
        ValueError: If the group is not world group.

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
        >>> from mindspore.communication import init
        >>> from mindspore.communication.symmetric_memory_func import create_symmetric_memory
        >>>
        >>> init()
        >>> symmetric_memory = create_symmetric_memory((2, 2), ms.float32)
    """
    if not isinstance(shape, tuple):
        raise TypeError(f"shape must be tuple, but got {type(shape)}")
    if not isinstance(dtype, Type):
        raise TypeError(f"dtype must be type of mindspore dtype, but got type of {type(dtype)}")
    if group != GlobalComm.WORLD_COMM_GROUP:
        raise ValueError("Only support create symmetric memory in world group now.")
    output = create_symmetric_memory_op(shape, dtype, group)
    return output


def put_mem(target, target_offset, src, src_offset, size, target_pe=0, non_blocking=False):
    """
    Put memory from source tensor to target tensor at specified offset.

    Note:
        This is a one-sided communication operator.
        The target tensor must be a symmetric memory tensor created by
        :func:`create_symmetric_memory`.

    Args:
        target (Tensor): The target tensor, must be a symmetric memory tensor.
        target_offset (Tensor): The offset in target tensor, must be a tensor with shape (1,) and dtype int64.
        src (Tensor): The source tensor.
        src_offset (Tensor): The offset in source tensor, must be a tensor with shape (1,) and dtype int64.
        size (Tensor): The size of memory to copy, must be a tensor with shape (1,) and dtype int64.
        target_pe (int, optional): The target processing element rank. Default: 0.
        non_blocking (bool, optional): Whether to perform non-blocking operation. Default: False.

    Returns:
        Tensor, the target tensor after memory copy.

    Raises:
        TypeError: If any input tensor is not a Tensor, or target_pe is not an int,
            or non_blocking is not a bool.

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
        >>> from mindspore.communication import init
        >>> from mindspore.communication.symmetric_memory_func import create_symmetric_memory, put_mem
        >>> import numpy as np
        >>>
        >>> init()
        >>> # Create symmetric memory on all ranks
        >>> target = create_symmetric_memory((2, 2), ms.float32)
        >>> # Create source tensor
        >>> src = ms.Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), ms.float32)
        >>> # Put memory from src to target on rank 0
        >>> target_offset = ms.Tensor([0], ms.int64)
        >>> src_offset = ms.Tensor([0], ms.int64)
        >>> size = ms.Tensor([4], ms.int64)  # 4 elements
        >>> target = put_mem(target, target_offset, src, src_offset, size, target_pe=0)
    """
    if not isinstance(target, Tensor):
        raise TypeError(f"target must be a Tensor, but got {type(target)}")
    if not isinstance(target_offset, Tensor) or target_offset.shape != (1,) or target_offset.dtype != ms.int64:
        raise TypeError(f"target_offset must be a Tensor with shape (1,) and dtype int64, but got shape {target_offset.shape} and dtype {target_offset.dtype}")
    if not isinstance(src, Tensor):
        raise TypeError(f"src must be a Tensor, but got {type(src)}")
    _check_all_tensor_same_dtype([target, src])
    if not isinstance(src_offset, Tensor) or src_offset.shape != (1,) or src_offset.dtype != ms.int64:
        raise TypeError(f"src_offset must be a Tensor with shape (1,) and dtype int64, but got shape {src_offset.shape} and dtype {src_offset.dtype}")
    if not isinstance(size, Tensor) or size.shape != (1,) or size.dtype != ms.int64:
        raise TypeError(f"size must be a Tensor with shape (1,) and dtype int64, but got shape {size.shape} and dtype {size.dtype}")
    if not isinstance(target_pe, int):
        raise TypeError(f"target_pe must be an int, but got {type(target_pe)}")
    process_group_ranks = get_process_group_ranks()
    if target_pe not in process_group_ranks:
        raise ValueError(f"target_pe {target_pe} must be in group ranks {process_group_ranks}")
    if not isinstance(non_blocking, bool):
        raise TypeError(f"non_blocking must be a bool, but got {type(non_blocking)}")
    
    output = put_mem_op(target, target_offset, src, src_offset, size, target_pe, non_blocking)
    return output


def get_mem(target, target_offset, src, src_offset, size, target_pe=0, non_blocking=False):
    """
    Get data with size from source symmetric tensor of the target_pe rank, and copy it to 
    local target tensor at specified offset.

    Note:
        This is a one-sided communication operator based on symmetric memory.
        The src tensor must be a symmetric memory tensor created by
        :func:`create_symmetric_memory`.

    Args:
        target (Tensor): The target tensor.
        target_offset (Tensor): The offset in target tensor, must be a tensor with shape (1,) and dtype int64.
        src (Tensor): The source tensor, must be a symmetric memory tensor.
        src_offset (Tensor): The offset in source tensor, must be a tensor with shape (1,) and dtype int64.
        size (Tensor): The size of memory to copy, must be a tensor with shape (1,) and dtype int64.
        target_pe (int, optional): The target processing element rank. Default: 0.
        non_blocking (bool, optional): Whether to perform non-blocking operation. Default: False.

    Returns:
        Tensor, the target tensor after memory copy.

    Raises:
        TypeError: If any input tensor is not a Tensor, or target_pe is not an int,
            or non_blocking is not a bool.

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
        >>> from mindspore.communication import init
        >>> from mindspore.communication.symmetric_memory_func import create_symmetric_memory, get_mem
        >>> import numpy as np
        >>>
        >>> init()
        >>> # Create symmetric memory on all ranks
        >>> src = create_symmetric_memory((2, 2), ms.float32)
        >>> # Create target tensor
        >>> target = ms.Tensor(np.zeros((2, 2), dtype=np.float32))
        >>> # Get memory from src on rank 0 to target
        >>> target_offset = ms.Tensor([0], ms.int64)
        >>> src_offset = ms.Tensor([0], ms.int64)
        >>> size = ms.Tensor([4], ms.int64)  # 4 elements
        >>> target = get_mem(target, target_offset, src, src_offset, size, target_pe=0)
    """
    if not isinstance(target, Tensor):
        raise TypeError(f"target must be a Tensor, but got {type(target)}")
    if not isinstance(target_offset, Tensor) or target_offset.shape != (1,) or target_offset.dtype != ms.int64:
        raise TypeError(f"target_offset must be a Tensor with shape (1,) and dtype int64, but got shape {target_offset.shape} and dtype {target_offset.dtype}")
    if not isinstance(src, Tensor):
        raise TypeError(f"src must be a Tensor, but got {type(src)}")
    _check_all_tensor_same_dtype([target, src])
    if not isinstance(src_offset, Tensor) or src_offset.shape != (1,) or src_offset.dtype != ms.int64:
        raise TypeError(f"src_offset must be a Tensor with shape (1,) and dtype int64, but got shape {src_offset.shape} and dtype {src_offset.dtype}")
    if not isinstance(size, Tensor) or size.shape != (1,) or size.dtype != ms.int64:
        raise TypeError(f"size must be a Tensor with shape (1,) and dtype int64, but got shape {size.shape} and dtype {size.dtype}")    
    if not isinstance(target_pe, int):
        raise TypeError(f"target_pe must be an int, but got {type(target_pe)}")
    process_group_ranks = get_process_group_ranks()
    if target_pe not in process_group_ranks:
        raise ValueError(f"target_pe {target_pe} must be in group ranks {process_group_ranks}")
    if not isinstance(non_blocking, bool):
        raise TypeError(f"non_blocking must be a bool, but got {type(non_blocking)}")
    
    output = get_mem_op(target, target_offset, src, src_offset, size, target_pe, non_blocking)
    return output


def signal_op(signal, signal_offset, signal_value, signal_op=0, target_pe=0):
    """
    Perform signal operation on symmetric memory.

    Note:
        This is a one-sided communication operator.
        The signal tensor must be a symmetric memory tensor created by
        :func:`create_symmetric_memory`.

    Args:
        signal (Tensor): The signal tensor, must be a symmetric memory tensor with dtype int32.
        signal_offset (Tensor): The offset in signal tensor, must be a tensor with shape (1,) and dtype int64.
        signal_value (Tensor): The signal value to set, must be a tensor with shape (1,) and dtype int32.
        signal_op (str, optional): The signal operation type. Default: 'set'.
            - 'set': Set the signal value directly.
            - 'add': Add the signal value.
        target_pe (int, optional): The target processing element rank. Default: 0.

    Returns:
        Tensor, the signal tensor after operation.

    Raises:
        TypeError: If any input tensor is not a Tensor, signal_op is not a str,
            or target_pe is not a int.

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
        >>> from mindspore.communication import init
        >>> from mindspore.communication.symmetric_memory_func import create_symmetric_memory, signal_op
        >>> import numpy as np
        >>>
        >>> init()
        >>> # Create symmetric memory for signal
        >>> signal = create_symmetric_memory((1,), ms.int32)
        >>> # Set signal value to 1
        >>> signal_offset = ms.Tensor([0], ms.int64)
        >>> signal_value = ms.Tensor([1], ms.int32)
        >>> signal = signal_op(signal, signal_offset, signal_value, signal_op='set', target_pe=0)
        >>> print(signal)
        [1]
        >>> # Add signal value to original 1
        >>> signal = signal_op(signal, signal_offset, signal_value, signal_op='add', target_pe=0)
        >>> print(signal)
        [2]
    """
    if not isinstance(signal, Tensor) or signal.dtype != ms.int32:
        raise TypeError(f"signal must be a Tensor with dtype int32, but got dtype {signal.dtype}")
    if not isinstance(signal_offset, Tensor) or signal_offset.shape != (1,) or signal_offset.dtype != ms.int64:
        raise TypeError(f"signal_offset must be a Tensor with shape (1,) and dtype int64, but got shape {signal_offset.shape} and dtype {signal_offset.dtype}")
    if not isinstance(signal_value, Tensor) or signal_value.shape != (1,) or signal_value.dtype != ms.int32:
        raise TypeError(f"signal_value must be a Tensor with shape (1,) and dtype int32, but got shape {signal_value.shape} and dtype {signal_value.dtype}")
    if not isinstance(signal_op, str):
        raise TypeError(f"signal_op must be a str, but got {type(signal_op)}")
    if signal_op not in ['set', 'add']:
        raise ValueError(f"signal_op must be 'set' or 'add', but got {signal_op}")
    if not isinstance(target_pe, int):
        raise TypeError(f"target_pe must be an int, but got {type(target_pe)}")
    process_group_ranks = get_process_group_ranks()
    if target_pe not in process_group_ranks:
        raise ValueError(f"target_pe {target_pe} must be in group ranks {process_group_ranks}")
    
    output = signal_op_op(signal, signal_offset, signal_value, signal_op, target_pe)
    return output


def put_mem_signal(target, target_offset, src, src_offset, size, signal, signal_offset, 
                   signal_value, signal_op=0, target_pe=0, non_blocking=False):
    """
    Put memory from source tensor to target tensor and set signal in one operation.

    Note:
        This is a one-sided communication operator that combines put_mem and signal_op operations.
        Both target and signal tensors must be a symmetric memory tensor created by
        :func:`create_symmetric_memory`.

    Args:
        target (Tensor): The target tensor, must be a symmetric memory tensor.
        target_offset (Tensor): The offset in target tensor, must be a tensor with shape (1,) and dtype int64.
        src (Tensor): The source tensor.
        src_offset (Tensor): The offset in source tensor, must be a tensor with shape (1,) and dtype int64.
        size (Tensor): The size of memory to copy, must be a tensor with shape (1,) and dtype int64.
        signal (Tensor): The signal tensor, must be a symmetric memory tensor with dtype int32.
        signal_offset (Tensor): The offset in signal tensor, must be a tensor with shape (1,) and dtype int64.
        signal_value (Tensor): The signal value to set, must be a tensor with shape (1,) and dtype int32.
        signal_op (str, optional): The signal operation type. Default: 'set'.
            - 'set': Set the signal value directly.
            - 'add': Add the signal value.
        target_pe (int, optional): The target processing element rank. Default: 0.
        non_blocking (bool, optional): Whether to perform non-blocking operation. Default: False.

    Returns:
        tuple[Tensor, Tensor], (target, signal) tensors after operation.

    Raises:
        TypeError: If any input tensor is not a Tensor, signal_op is not a str,
            or target_pe is not an int, or non_blocking is not a bool.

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
        >>> from mindspore.communication import init
        >>> from mindspore.communication.symmetric_memory_func import create_symmetric_memory, put_mem_signal
        >>> import numpy as np
        >>>
        >>> init()
        >>> # Create symmetric memory for target and signal
        >>> target = create_symmetric_memory((2, 2), ms.float32)
        >>> signal = create_symmetric_memory((1,), ms.int32)
        >>> # Create source tensor
        >>> src = ms.Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), ms.float32)
        >>> # Put memory and set signal in one operation
        >>> target_offset = ms.Tensor([0], ms.int64)
        >>> src_offset = ms.Tensor([0], ms.int64)
        >>> size = ms.Tensor([4], ms.int64)  # 4 elements
        >>> signal_offset = ms.Tensor([0], ms.int64)
        >>> signal_value = ms.Tensor([1], ms.int32)
        >>> target, signal = put_mem_signal(
        ...     target, target_offset, src, src_offset, size, signal, signal_offset, 
        ...     signal_value, signal_op='set', target_pe=0)
    """
    if not isinstance(target, Tensor):
        raise TypeError(f"target must be a Tensor, but got {type(target)}")
    if not isinstance(target_offset, Tensor) or target_offset.shape != (1,) or target_offset.dtype != ms.int64:
        raise TypeError(f"target_offset must be a Tensor with shape (1,) and dtype int64, but got shape {target_offset.shape} and dtype {target_offset.dtype}")
    if not isinstance(src, Tensor):
        raise TypeError(f"src must be a Tensor, but got {type(src)}")
    _check_all_tensor_same_dtype([target, src])
    if not isinstance(src_offset, Tensor) or src_offset.shape != (1,) or src_offset.dtype != ms.int64:
        raise TypeError(f"src_offset must be a Tensor with shape (1,) and dtype int64, but got shape {src_offset.shape} and dtype {src_offset.dtype}")
    if not isinstance(size, Tensor) or size.shape != (1,) or size.dtype != ms.int64:
        raise TypeError(f"size must be a Tensor with shape (1,) and dtype int64, but got shape {size.shape} and dtype {size.dtype}")
    if not isinstance(signal, Tensor):
        raise TypeError(f"signal must be a Tensor, but got {type(signal)}")
    if not isinstance(signal_offset, Tensor) or signal_offset.shape != (1,) or signal_offset.dtype != ms.int64:
        raise TypeError(f"signal_offset must be a Tensor with shape (1,) and dtype int64, but got shape {signal_offset.shape} and dtype {signal_offset.dtype}")
    if not isinstance(signal_value, Tensor) or signal_value.shape != (1,) or signal_value.dtype != ms.int32:
        raise TypeError(f"signal_value must be a Tensor with shape (1,) and dtype int32, but got shape {signal_value.shape} and dtype {signal_value.dtype}")    
    if not isinstance(signal_op, str):
        raise TypeError(f"signal_op must be a str, but got {type(signal_op)}")
    if signal_op not in ['set', 'add']:
        raise ValueError(f"signal_op must be 'set' or 'add', but got {signal_op}")
    if not isinstance(target_pe, int):
        raise TypeError(f"target_pe must be an int, but got {type(target_pe)}")
    process_group_ranks = get_process_group_ranks()
    if target_pe not in process_group_ranks:
        raise ValueError(f"target_pe {target_pe} must be in group ranks {process_group_ranks}")
    if not isinstance(non_blocking, bool):
        raise TypeError(f"non_blocking must be a bool, but got {type(non_blocking)}")
    
    target_out, signal_out = put_mem_signal_op(
        target, target_offset, src, src_offset, size, signal, signal_offset, 
        signal_value, signal_op, target_pe, non_blocking
    )
    return target_out, signal_out


def signal_wait_until(depend_target, signal, signal_offset, compare_value, compare_op='eq'):
    """
    Wait until the signal value satisfies the compare condition.

    Note:
        This is a one-sided communication operator.
        The signal tensor must be a symmetric memory tensor created by
        :func:`create_symmetric_memory`.

    Args:
        depend_target (Tensor): The dependent target tensor.
        signal (Tensor): The signal tensor, must be a symmetric memory tensor with dtype int32.
        signal_offset (Tensor): The offset in signal tensor, the shape must be (1,) and dtype int64.
        compare_value (Tensor): The value to compare with, the shape must be (1,) and dtype int32.
        compare_op (str, optional): The comparison operator type. Default: 'eq'.
            - 'eq': Equal to.
            - 'gt': Greater than.
            - 'lt': Less than.

    Returns:
        Tensor, the depend_target tensor after waiting.

    Raises:
        TypeError: If any input tensor is not a Tensor, or compare_op is not a str.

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
        >>> from mindspore.communication import init
        >>> from mindspore.communication.symmetric_memory_func import create_symmetric_memory, signal_wait_until
        >>> import numpy as np
        >>>
        >>> init()
        >>> # Create symmetric memory for signal
        >>> signal = create_symmetric_memory((1,), ms.int32)
        >>> # Create depend target tensor
        >>> depend_target = ms.Tensor(np.array([1.0]), ms.float32)
        >>> # Wait until signal value is equal to 1
        >>> signal_offset = ms.Tensor([0], ms.int64)
        >>> compare_value = ms.Tensor([0], ms.int32)
        >>> depend_target = signal_wait_until(
        ...     depend_target, signal, signal_offset, compare_value, compare_op='eq')
    """
    if not isinstance(depend_target, Tensor):
        raise TypeError(f"depend_target must be a Tensor, but got {type(depend_target)}")
    if not isinstance(signal, Tensor) or signal.dtype != ms.int32:
        raise TypeError(f"signal must be a Tensor with dtype int32, but got dtype {signal.dtype}")
    if not isinstance(signal_offset, Tensor) or signal_offset.shape != (1,) or signal_offset.dtype != ms.int64:
        raise TypeError(f"signal_offset must be a Tensor with shape (1,) and dtype int64, but got shape {signal_offset.shape} and dtype {signal_offset.dtype}")
    if not isinstance(compare_value, Tensor) or compare_value.shape != (1,) or compare_value.dtype != ms.int32:
        raise TypeError(f"compare_value must be a Tensor with shape (1,) and dtype int32, but got shape {compare_value.shape} and dtype {compare_value.dtype}")    
    
    if not isinstance(compare_op, str):
        raise TypeError(f"compare_op must be a str, but got {type(compare_op)}")
    if compare_op not in ['eq', 'gt', 'lt']:
        raise ValueError(f"compare_op must be 'eq', 'gt' or 'lt', but got {compare_op}")
    
    output = signal_wait_until_op(depend_target, signal, signal_offset, compare_value, compare_op)
    return output
