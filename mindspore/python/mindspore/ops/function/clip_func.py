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

"""Defines clip operators with functional form."""

import numpy as np
import mindspore.ops as ops
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.common.tensor import Tensor
from mindspore.common import dtype as mstype
from mindspore.ops.primitive import constexpr


@constexpr
def raise_value_error(info):
    raise ValueError(info)


def moveaxis(axis, ndim):
    axismoved = [0 for _ in range(len(axis))]
    for i in range(len(axis)):
        axismoved[i] = ndim + axis[i] if axis[i] < 0 else axis[i]
    return tuple(axismoved)


def norm(x, axis, norm_type=2.0):
    inf = float('inf')
    if norm_type == inf:
        return x.abs().max(axis=axis, keepdims=True)
    elif norm_type == -inf:
        return x.abs().min(axis=axis, keepdims=True)
    elif norm_type == 0.0:
        return (x != 0).astype(x.dtype).sum(axis=axis, keepdims=True)
    elif norm_type == 1.0:
        return x.abs().sum(axis=axis, keepdims=True)
    else:
        return x.pow(norm_type).sum(axis=axis, keepdims=True).pow(1/norm_type)


def clip_by_norm(x, max_norm, axis=None, norm_type=2.0):
    r"""
    This function is used to clip tensor to a maximum :math:`L_p`-norm. If the :math:`L_p`-norm of the input 'x' is not
    greater than the input `max_norm`, the output tensor remains unchanged. Otherwise the output tensor will be
    normalized as:

        .. math::
            \text{output}(x) = \frac{\text{max_norm} * x}{L_p(x)},

        where :math:`L_p(x)` is the :math:`L_p`-norm of :math:`x`.

    Inputs:
        x (Tensor): Input data.
        max_norm (Union(Tensor, float, int)): A float value or int value, or Tensor of shape :math:`()` or :math:`(1)`. 
                                              Or a shape can be broadcast to the shape of `x`. 
        axis (Union[None, int, tuple(int), list(int)]): The dimensions to use for computing the norm. 
                                                        If `None` (the default), uses all dimensions.
        norm_type (Union(Tensor, float, int)): The type of the used p-norm, must be one of float or int, or Tensor of 
                                               shape :math:`()` or :math:`(1)`. Default is 2.0 means the :math:`L_2`-norm of :math:`x`.

    Outputs:
        Tensor, clipped Tensor, whose shape is the same as `x` and type is float32.

    Raises:
        TypeError: If dtype of `x` is not Tensor.
        TypeError: If dtype of `max_norm` is not one of float, int, Tensor.
        TypeError: If dtype of`axis` is not one of None, int, tuple(int) and list(int).
        TypeError: If dtype of `norm_type` is not one of float, int, 0-D Tensor, 1-D Tensor.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> import mindspore
        >>> from mindspore import Tensor
        >>> from mindspore.ops import functional as F
        >>> x = Tensor(np.random.randint(0, 10, [6, 16]), mindspore.float32)
        >>> max_norm = Tensor(np.array([10]).astype(np.float32))
        >>> output, tensor_norm = F.clip_by_norm(x, max_norm)
        >>> print(output.shape)
        (6, 16)
        >>> print(tensor_norm.shape)
        (1, 1)
    """
    
    if not isinstance(x, Tensor):
        raise_value_error("The type of input 'x' must be Tensor")
    ntype = F.dtype(x)
    x = F.cast(x, mstype.float64)

    if isinstance(max_norm, (float, int)):
        max_norm = Tensor(max_norm, mstype.float64)
    max_norm = F.cast(max_norm, mstype.float64)
    try:
        ops.BroadcastTo(x.shape)(max_norm)
    except:
        raise_value_error(f"The shape of 'max_norm': {max_norm.shape} can not broadcast to the shape of input: {x.shape}.")

    if not isinstance(axis, (tuple, list, int, type(None))):
        raise_value_error(f"The type of 'axis' must be one of (tuple, list, int, None), but got {type(axis)}.")
    if axis == None:
        axis = tuple(range(x.ndim))
    if isinstance(axis, int):
        axis = (axis,)
    for i in range(len(axis)):
        if not isinstance(axis[i], int):
            raise_value_error(f"Each axis should be integer, but got {type(axis[i])} in {axis}.")
        if not ((0 <= axis[i] < x.ndim) or (-x.ndim <= axis[i] <= -1)):
            raise_value_error(f"The 'axis' must be in the range of [-{x.ndim}, {x.ndim}), but got {axis[i]}.")
    axis = moveaxis(tuple(axis), x.ndim)
    if len(axis) > x.ndim or len(set(axis)) < len(axis):
        raise_value_error(f"The element of parameter 'axis' can not be duplicate, but got {axis}.")
    
    if not isinstance(norm_type, (Tensor, float, int)):
        raise_value_error(f"The type of 'norm_type' must be one of (Tensor, float, int), but got {type(norm_type)}.")
    if isinstance(norm_type, Tensor):
        if norm_type.ndim == 0:
            norm_type = norm_type.asnumpy()
        elif norm_type.ndim == 1:
            norm_type = norm_type.asnumpy()[0]
        else:
            raise_value_error(f"when 'norm_type' is Tensor, it should be 0-D or 1-D Tensor, but got {norm_type.ndim}-D.")

    norm_type = float(norm_type)
    tensor_norm = norm(x, axis, norm_type)
    clip_coef = max_norm / (tensor_norm + 1e-6)
    clip_coef_clamped = clip_coef.clip(None, 1.0)
    clip_result = F.cast(ops.mul(x, clip_coef_clamped), ntype)
    return clip_result, tensor_norm


def clip_list_by_norm(x, max_norm, axis=None, norm_type=2.0):
    r"""
    Clips list of tensors to a maximum :math:`L_p`-norm.

    Note:
        `x` should be a tuple or list of tensors. Otherwise, it will raise an error.

    Returns:
          (Union(tuple[Tensor], list[Tensor])), a tuple or a list of clipped Tensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    """

    if not isinstance(x, (tuple, list)):
        raise_value_error("The input of 'clip_list_by_norm' must be tuple[Tensor] or list[Tensor]")

    total_norm = ops.stack([ clip_by_norm(v, max_norm, axis, norm_type)[1] for v in x ])
    total_norm = clip_by_norm(total_norm, max_norm, None, norm_type)[1]
    total_norm = F.reshape(total_norm, (1,))
    clip_coef = max_norm / (total_norm + 1e-6)
    clip_coef_clamped = clip_coef.clip(None, 1.0)
    clip_results = []
    for v in x:
        clip_results.append(F.cast(ops.mul(v, clip_coef_clamped), F.dtype(v)))
    if isinstance(x, tuple):
        clip_results = tuple(clip_results)
    return clip_results, total_norm


@constexpr
def _check_output_shape(input_shape, out_shape, prim_name=None):
    msg_prefix = f"For '{prim_name}', the" if prim_name else "The"
    if input_shape != out_shape:
        raise ValueError(f"{msg_prefix} input 'x' shape must be equal to the output shape, but got "
                         f"input 'x' shape {input_shape}, output shape {out_shape}.")


def check_np_type(np_dtype, is_max_val):
    if not (np.issubsctype(np_dtype, np.floating) or np.issubsctype(np_dtype, np.integer) or
            np.issubsctype(np_dtype, np.complex64) or np.issubsctype(np_dtype, np.complex128) or
            np.issubsctype(np_dtype, np.bool_)):
        value_info = ("clip_value_max", "clip_value_min") if is_max_val else ("clip_value_min", "clip_value_max")
        raise ValueError(f"When {value_info[0]} is none, The date type of {value_info[1]} only support integer,"
                         f"floating, bool, complex64 or complex128. But got {np_dtype}")


@constexpr
def create_max_min_value(ms_type, is_max_val):
    """create max or min value"""
    np_dtype = mstype.dtype_to_nptype(ms_type)
    check_np_type(np_dtype, is_max_val)
    if np.issubsctype(np_dtype, np.floating):
        val = np.finfo(np_dtype).max if is_max_val else np.finfo(np_dtype).min
    elif np.issubsctype(np_dtype, np.integer):
        val = np.iinfo(np_dtype).max if is_max_val else np.iinfo(np_dtype).min
    elif np.issubsctype(np_dtype, np.complex64):
        val = np.finfo(np.float32).max if is_max_val else np.finfo(np.float32).min
        val = np.complex64(np.complex(val, val))
    elif np.issubsctype(np_dtype, np.complex128):
        val = np.finfo(np.float64).max if is_max_val else np.finfo(np.float64).min
        val = np.complex128(np.complex(val, val))
    else:
        val = np.bool_(True) if is_max_val else np.bool_(False)
    return Tensor(val, ms_type)


@constexpr
def raise_clip_value_error():
    raise ValueError("At least one of 'clip_value_min' or 'clip_value_max' must not be None")


def clip_by_value(x, clip_value_min=None, clip_value_max=None):
    r"""
    Clips tensor values to a specified min and max.

    Limits the value of :math:`x` to a range, whose lower limit is `clip_value_min`
    and upper limit is `clip_value_max` .

    .. math::

        out_i= \left\{
        \begin{array}{align}
            clip\_value\_max & \text{ if } x_i\ge  clip\_value\_max \\
            x_i & \text{ if } clip\_value\_min \lt x_i \lt clip\_value\_max \\
            clip\_value\_min & \text{ if } x_i \le clip\_value\_min \\
        \end{array}\right.

    Note:
        `clip_value_min` needs to be less than or equal to `clip_value_max` . The data type of x, `clip_value_min` and
        `clip_value_max` should support implicit type conversion and cannot all be bool type.

    Args:
          x (Tensor): Input data. The shape is :math:`(N,*)` where :math:`*` means, any number of additional dimensions.
          clip_value_min (Union(Tensor, float, int)): The minimum value. `clip_value_min` and `clip_value_max` cannot be all None.
                                                      Default: None.
          clip_value_max (Union(Tensor, float, int)): The maximum value. `clip_value_min` and `clip_value_max` cannot be all None.
                                                      Default: None.

    Returns:
          Tensor, a clipped Tensor. The data type is the one with higher precision or higher digits among
          the x, `clip_value_min` and `clip_value_max` .

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import Tensor, ops
        >>> import numpy as np
        >>> min_value = Tensor(5, mindspore.float32)
        >>> max_value = Tensor(20, mindspore.float32)
        >>> x = Tensor(np.array([[1., 25., 5., 7.], [4., 11., 6., 21.]]), mindspore.float32)
        >>> output = ops.clip_by_value(x, min_value, max_value)
        >>> print(output)
        [[ 5. 20.  5.  7.]
         [ 5. 11.  6. 20.]]
    """

    min_op = P.Minimum()
    max_op = P.Maximum()
    if clip_value_min is None and clip_value_max is None:
        raise_clip_value_error()
    if isinstance(clip_value_min, int):
        clip_value_min = Tensor(clip_value_min, mstype.int32)
    if isinstance(clip_value_min, float):
        clip_value_min = Tensor(clip_value_min, mstype.float32)
    if isinstance(clip_value_max, int):
        clip_value_max = Tensor(clip_value_max, mstype.int32)
    if isinstance(clip_value_max, float):
        clip_value_max = Tensor(clip_value_max, mstype.float32)
    if clip_value_min is None:
        clip_value_min = create_max_min_value(F.dtype(clip_value_max), False)
    if clip_value_max is None:
        clip_value_max = create_max_min_value(F.dtype(clip_value_min), True)
    x_min = min_op(x, clip_value_max)
    x_max = max_op(x_min, clip_value_min)
    _check_output_shape(F.shape(x), F.shape(x_max), 'clip_by_value')
    return x_max


def clip_list_by_value(x, clip_value_min=None, clip_value_max=None):
    r"""
    Clips list of tensors' values to a specified min and max.

    Note:
        `x` should be a tuple or list of tensors. Otherwise, it will raise an error.

    Returns:
          (Union(tuple[Tensor], list[Tensor])), a tuple or a list of clipped Tensor. The data type is the one with higher precision or higher digits among
          the x, `clip_value_min` and `clip_value_max` .

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    """
    
    if not isinstance(x, (tuple, list)):
        raise_value_error("The input of 'clip_list_by_value' must be tuple[Tensor] or list[Tensor]")
    clip_results = [ clip_by_value(v, clip_value_min, clip_value_max) for v in x ]
    if isinstance(x, tuple):
        clip_results = tuple(clip_results)
    return clip_results


__all__ = [
    'clip_by_norm',
    'clip_list_by_norm',
    'clip_by_value',
    'clip_list_by_value'
]
__all__.sort()
