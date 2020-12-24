# Copyright 2021 Huawei Technologies Co., Ltd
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
"""logical operations, the function docs are adapted from Numpy API."""


from .math_ops import _apply_tensor_op
from ..ops import functional as F

from .array_creations import _get_shape
from .utils import _check_input_tensor

def not_equal(x1, x2, out=None, where=True, dtype=None):
    """
    Returns (x1 != x2) element-wise.

    Args:
        x1 (Tensor): first input tensor to be compared.
        x2 (Tensor): second input tensor to be compared.
        out (Tensor or None, optional): defaults to None.
        where (Tensor or None, optional): For any non-default value of type other
            than Tensor or None, the output retains its original value.
            This condition is broadcast over the input. At locations where the
            condition is True, the out array will be set to the ufunc result.
            Elsewhere, the out array will retain its original value. Note that
            if an uninitialized out array is created via the default out=None,
            locations within it where the condition is False will remain
            uninitialized.
        dtype (data type, optional): defaults to None. Overrides the dtype of the
            output Tensor.

    Returns:
       Tensor or scalar, element-wise comparison of x1 and x2. Typically of type
       bool, unless dtype=object is passed. This is a scalar if both x1 and x2 are
       scalars.

    Raises:
        TypeError: if the input is not a tensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore.numpy as np
        >>> a = np.asarray([1, 2])
        >>> b = np.asarray([[1, 3],[1, 4]])
        >>> np.not_equal(a, b)
    """
    _check_input_tensor(x1, x2)
    return _apply_tensor_op(F.not_equal, x1, x2, out=out, where=where, dtype=dtype)


def less_equal(x1, x2, out=None, where=True, dtype=None):
    """
    Returns the truth value of (x1 <= x2) element-wise.

    Note:
        Numpy arguments casting, order, dtype, subok, signature, and extobj are
        not supported.
        When argument where is provided, argument out must have a tensor value.
        Argument out is not supported for storing the result, however it can be
        used in combination with argument where to set the value at indices for
        which where is set to False.
        On GPU, the supported dtypes are np.float16, np.float32, np.float64,
        np.int8, np.int16, np.int32, np.int64, and np.UInt8.
        On CPU, the supported dtypes are np.float16, np.float32, np.float64,
        np.int8, np.int16, np.int32, and np.int64.

    Args:
        x1, x2 (Tensor): Input arrays. If x1.shape != x2.shape, they must be
            broadcastable to a common shape (which becomes the shape of the ouput).
        out (Tensor or None, optional): defaults to None.
        where (Tensor or None, optional): For any non-default value of type other
            than Tensor or None, the output retains its original value.
            This condition is broadcast over the input. At locations where the
            condition is True, the out array will be set to the ufunc result.
            Elsewhere, the out array will retain its original value. Note that
            if an uninitialized out array is created via the default out=None,
            locations within it where the condition is False will remain
            uninitialized.
        dtype (data type, optional): defaults to None. Overrides the dtype of the
            output Tensor.

    Returns:
       Tensor or scalar, element-wise comparison of x1 and x2. Typically of type
       bool, unless dtype=object is passed. This is a scalar if both x1 and x2 are
       scalars.

    Raises:
        TypeError: if the input is not a tensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> output = np.less_equal(np.array([4, 2, 1]), np.array([2, 2, 2]))
        >>> print(output)
        [False  True  True]
    """
    _check_input_tensor(x1, x2)
    return _apply_tensor_op(F.less_equal, x1, x2, out=out, where=where, dtype=dtype)


def less(x1, x2, out=None, where=True, dtype=None):
    """
    Returns the truth value of (x1 < x2) element-wise.

    Note:
        Numpy arguments casting, order, dtype, subok, signature, and extobj are
        not supported.
        When argument where is provided, argument out must have a tensor value.
        Argument out is not supported for storing the result, however it can be
        used in combination with argument where to set the value at indices for
        which where is set to False.
        On GPU, the supported dtypes are np.float16, np.float32, np.int32, and
        np.int64.
        On CPU, the supported dtypes are np.float16, np.float32, np.float64,
        np.int16, np.int32, and np.int64.

    Args:
        x1, x2 (Tensor): Input arrays. If x1.shape != x2.shape, they must be
            broadcastable to a common shape (which becomes the shape of the ouput).
        out (Tensor or None, optional): defaults to None.
        where (Tensor or None, optional): For any non-default value of type other
            than Tensor or None, the output retains its original value.
            This condition is broadcast over the input. At locations where the
            condition is True, the out array will be set to the ufunc result.
            Elsewhere, the out array will retain its original value. Note that
            if an uninitialized out array is created via the default out=None,
            locations within it where the condition is False will remain
            uninitialized.
        dtype (data type, optional): defaults to None. Overrides the dtype of the
            output Tensor.

    Returns:
       Tensor or scalar, element-wise comparison of x1 and x2. Typically of type
       bool, unless dtype=object is passed. This is a scalar if both x1 and x2 are
       scalars.

    Raises:
        TypeError: if the input is not a tensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> output = np.less(np.array([1, 2]), np.array([2, 2]))
        >>> print(output)
        [ True False]
    """
    _check_input_tensor(x1, x2)
    return _apply_tensor_op(F.less, x1, x2, out=out, where=where, dtype=dtype)
