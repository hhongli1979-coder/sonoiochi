# Copyright 2022 Huawei Technologies Co., Ltd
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

"""Operators for debug function."""

from mindspore.ops.operations.debug_ops import Print
from mindspore.ops._primitive_cache import _get_cache_prim
from mindspore.common.tensor import Tensor
from mindspore.ops import operations as P


def print_(*input_x):
    """
    Outputs the inputs to stdout. The outputs are printed to screen by default.
    It can also be saved in a file by setting the parameter  `print_file_path` in `context`.
    Once set, the output will be saved in the file specified by print_file_path.
    :func:`mindspore.parse_print` can be employed to reload the data.
    For more information, please refer to :func:`mindspore.set_context` and :func:`mindspore.parse_print`.

    Note:
        In pynative mode, please use python print function.
        In Ascend platform with graph mode, the bool, int and float would be converted into Tensor to print, and
        str remains unchanged.
        This function is used for debugging.

    Args:
        input_x (Union[Tensor, bool, int, float, str, tuple, list]): The inputs of print_.
            Supports multiple inputs which are separated by ','.

    Returns:
        Invalid value, should be ignored.

    Raises:
        TypeError: If `input_x` is not one of the following: Tensor, bool, int, float, str, tuple or list.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> x = Tensor(np.ones([2, 1]).astype(np.int32))
        >>> y = Tensor(np.ones([2, 2]).astype(np.int32))
        >>> result = ops.print_('Print Tensor x and Tensor y:', x, y)
        Print Tensor x and Tensor y:
        Tensor(shape=[2, 1], dtype=Int32, value=
        [[1],
         [1]])
        Tensor(shape=[2, 2], dtype=Int32, value=
        [[1, 1],
         [1, 1]])
    """
    print_op = _get_cache_prim(Print)()
    return print_op(*input_x)



def tensordump(file_name, tensor, mode='out'):
    """
    Save Tensor in numpy's npy format.
    In Parallel situation, tensordump will dump slice of data at each rank.
    Parameter mode is used to control tensordump behavior in parallel mode.
    In Ascend platform with graph mode, your code OpA --> OpB may compiled as OpA --> RedistributionOps --> OpB.
    In case of OpA --> OpB, the dump data of OpA's output is equal to OpB's input.
    But in case of OpA --> RedistributionOps --> OpB,
    The dump data of OpA's output is NOT equal to OpB's input (Due to the RedistributionOps).
    So the parameter mode is to handle this situation.
    Assume your python code wrote as:
    >>> construct(x):
    ...     o1 = OpA(x)
    ...     ops.tensordump('path', o1, mode)
    ...     o2 = OpB(o1)
    ...     return o2
    If the mode is 'out', the dump data contains only OpA's output.
    if the mode is 'all', the dump data contains both OpA's output and OpB's input.
    If the mode is 'in', the dump data contains only OpB's output.

    Note:
        The operator of tensordump doesn't support in control flow.
        If current ParallelMode is STANDALONE, mode should only be 'out'.
        Parameter mode will be set to 'out' if user doesn't config it.
        This function is used for debugging.
        The generate npy file format is: ID_fileName_netScopeName_dumpMode_rankID.

    Args:
        file_name (str): The path of the npy file saves.
        tensor (Tensor): The tensor that user want to dump.
        mode (str): used to control tensordump behavior, support ['in', 'out', 'all'].


    Returns:
        Invalid value, should be ignored.

    Raises:
        TypeError: If `file_name` is not str.
        TypeError: If `tensor` is not Tensor.
        TypeError: If `mode` is not str.
        ValueError: If `mode` is not in one of ['in', 'out', 'all'].


    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> import time
        >>> from mindspore import nn, Tensor, ops
        >>> ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
        >>> class Net(nn.Cell):
        ...     def __init__(self):
        ...         super(Net, self).__init__()
        ...
        ...     def construct(self, x):
        ...         x += 1.
        ...         ops.tensordump('add', x, 'out')
        ...         x /= 2.
        ...         ops.tensordump('div', x, 'all')
        ...         x *= 5.
        ...         ops.tensordump('mul', x, 'out')
        ...         return x
        ...
        >>> x = np.array([[1, 2, 3, 4], [5, 6, 7, 8]]).astype(np.float32)
        >>> input_x = Tensor(x)
        >>> net = Net()
        >>> out = net(input_x)
        >>> time.sleep(0.5)
        >>> add = np.load('/path/to/dumpdata.npy')
        >>> print(add)
        [[2. 3. 4. 5.]
         [6. 7. 8. 9.]]
    """
    if not isinstance(file_name, str):
        raise TypeError(f"Parameter file_name should only be build_in str type but got: {type(file_name)}")
    if not isinstance(tensor, Tensor):
        raise TypeError(f"Parameter tensor should only be Tensor type, but got: {type(tensor)}")
    if not isinstance(mode, str):
        raise TypeError(f"Parameter mode should only be build_in str type, but got: {type(mode)}")
    mode_list = ['out', 'in', 'all']
    if mode not in mode_list:
        raise ValueError(f"Parameter mode should in {mode_list}, but got {mode}")
    _tensordump = _get_cache_prim(P.TensorDump)(input_output=mode)
    return _tensordump(file_name, tensor)

__all__ = ['print_', 'tensordump']

__all__.sort()
