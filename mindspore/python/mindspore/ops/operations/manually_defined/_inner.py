# Copyright 2023 Huawei Technologies Co., Ltd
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
Inner-defined operators.
"""

from __future__ import absolute_import
from __future__ import division

from mindspore.ops.primitive import Primitive, prim_attr_register
from mindspore.ops._primitive_cache import _get_cache_prim


class TupleToTensor(Primitive):
    """
    TupleToTensor.
    """
    @prim_attr_register
    def __init__(self):
        """Initialize TupleToTensor"""

    def __call__(self, x, dtype):
        return self.infer_value(x, dtype)

    def infer_value(self, x, dtype):
        """infer value"""
        if x is None:
            return None
        if isinstance(x, range):
            x = tuple(x)
        if isinstance(x, tuple) and None not in x:
            return Tensor(x, dtype=dtype)
        return None


def tuple_to_tensor_(input_x, dtype):
    r"""
    Convert tuple to tensor

    If the type of the first number in the tuple is integer, the data type of the output tensor is int.
    Otherwise, the data type of the output tensor is float.

    .. note::
        This it is only for internal used. The input_tuple can be constant/variable value or dynamic length tuple.
        This primitive only have 'CPU' implementation, for other platform, it runs using heterogeneous.

    Inputs:
        - **input_tuple** (Tuple) - A tuple of numbers. These numbers have the same type. The shape is :math:`(N,)`
        - **dtype** (mindspore.dtype): The target data type. Default: mindspore.float32.

    Outputs:
        Tensor, if the input tuple contains `N` numbers, then the shape of the output tensor is (N,).

    Raises:
        TypeError: If `input_tuple` is not a tuple.
        ValueError: If length of `input_tuple` is less than 0.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    """
    tuple_to_tensor_op = _get_cache_prim(TupleToTensor)()
    return tuple_to_tensor_op(input_x, dtype)
