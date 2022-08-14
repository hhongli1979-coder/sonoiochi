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
from mindspore.ops import composite as C
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.common.tensor import Tensor
from mindspore.common import dtype as mstype
from mindspore.ops.primitive import constexpr
from mindspore.ops._primitive_cache import _get_cache_prim

inf = float('inf')

@constexpr
def raise_value_error(info):
    raise ValueError(info)


def convert_neg_axis(axis, ndim):
    axismoved = [0 for _ in range(len(axis))]
    for i in range(len(axis)):
        axismoved[i] = ndim + axis[i] if axis[i] < 0 else axis[i]
    return tuple(axismoved)


def cal_norm(x, axis, norm_type=2.0):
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
    axis = convert_neg_axis(tuple(axis), x.ndim)
    if len(axis) > x.ndim or len(set(axis)) < len(axis):
        raise_value_error(f"The element of parameter 'axis' can not be duplicate, but got {axis}.")
    
    if not isinstance(norm_type, (Tensor, float, int)):
        raise_value_error(f"The type of 'norm_type' must be one of (Tensor, float, int), but got {type(norm_type)}.")
    if isinstance(norm_type, Tensor):
        if norm_type.ndim == 1:
            norm_type = norm_type[0]
        elif norm_type.ndim > 1:
            raise_value_error(f"when 'norm_type' is Tensor, it should be 0-D or 1-D Tensor, but got {norm_type.ndim}-D.")

    norm_type = float(norm_type)
    tensor_norm = cal_norm(x, axis, norm_type)
    clip_coef = max_norm / (tensor_norm + 1e-6)
    clip_coef_clamped = clip_coef.clip(None, 1.0)
    clip_result = F.cast(ops.mul(x, clip_coef_clamped), ntype)
    return clip_result, tensor_norm


def _check_dtype(d1, d2):
    if mstype.float32 in (d1, d2):
        return mstype.float32
    if d1 == d2:
        return d1
    raise ValueError('dtype is not supported.')


def dot(a, b):
    res_dtype = _check_dtype(a.dtype, b.dtype)
    ndim_a, ndim_b = a.ndim, b.ndim
    if ndim_a == 0 or ndim_b == 0:
        return ops.tensor_mul(a, b)
    if ndim_a > 0 and ndim_b >= 2:
        perm = ops.make_range(ndim_b)
        perm = perm[:-2] + (perm[-1],) + (perm[-2],)
        b = ops.transpose(b, perm)

    if a.shape[-1] != b.shape[-1]:
        raise_value_error('shapes are not aligned')
    a_aligned = a.reshape(-1, a.shape[-1]).astype(mstype.float32)
    b_aligned = b.reshape(-1, b.shape[-1]).astype(mstype.float32)

    res = ops.matmul(a_aligned, b_aligned.T)
    res = res.reshape(a.shape[:-1] + b.shape[:-1])
    return res.astype(res_dtype)


def sqrt(x):
    return ops.sqrt(x.astype(mstype.float32))


def reciprocal(x):
    if isinstance(x, Tensor):
        reciprocal = _get_cache_prim(ops.Reciprocal)()
        return reciprocal(x)
    return 1/x


def bmm(x, y, transpose_x=False, transpose_y=False):
    return _get_cache_prim(ops.BatchMatMul)(transpose_x, transpose_y)(x, y)


def masked_fill_(inputs:Tensor, mask:Tensor, value:float):
    return ops.masked_fill(inputs, mask, value)


def norm(x, ord=None, axis=None, keepdims=False):
    # Immediately handle some default, simple, fast, and common cases.
    if axis is None:
        ndim = x.ndim
        if ((ord is None) or
            (ord in ('f', 'fro') and ndim == 2) or
            (ord == 2 and ndim == 1)):

            x = x.ravel()
            sqnorm = dot(x, x)
            ret = sqrt(sqnorm)
            if keepdims:
                ret = ret.reshape(ndim*[1])
            return ret

    # Normalize the `axis` argument to a tuple.
    nd = x.ndim
    if axis is None:
        axis = tuple(range(nd))
    elif not isinstance(axis, tuple):
        try:
            axis = int(axis)
        except Exception as e:
            raise TypeError("'axis' must be None, an integer or a tuple of integers") from e
        axis = (axis,)

    if len(axis) == 1:
        if ord == inf:
            return ops.abs(x).max(axis=axis, keepdims=keepdims)
        elif ord == -inf:
            return ops.abs(x).min(axis=axis, keepdims=keepdims)
        elif ord == 0:
            # Zero norm
            return (x != 0).astype(x.dtype).sum(axis=axis, keepdims=keepdims)
        elif ord == 1:
            # special case for speedup
            reduce_sum = _get_cache_prim(ops.ReduceSum)(keepdims)
            return ops.reduce_sum(ops.abs(x), axis=axis)
        elif ord is None or ord == 2:
            # special case for speedup
            conj = _get_cache_prim(ops.Conj)()
            s = conj(x) * x
            reduce_sum = _get_cache_prim(ops.ReduceSum)(keepdims)
            return sqrt(reduce_sum(s, axis=axis))
        # None of the str-type keywords for ord ('fro', 'nuc')
        # are valid for vectors
        elif isinstance(ord, str):
            raise_value_error(f"Invalid norm order '{ord}' for vectors")
        else:
            absx = ops.abs(x)
            absx **= ord
            reduce_sum = _get_cache_prim(ops.ReduceSum)(keepdims)
            ret = reduce_sum(absx, axis=axis)
            ret **= reciprocal(ord)
            if ops.isnan(ret):
                return ops.zeros_like(ret)
            return ret
    elif len(axis) == 2:
        row_axis, col_axis = axis
        row_axis = normalize_axis_index(row_axis, nd)
        col_axis = normalize_axis_index(col_axis, nd)
        if row_axis == col_axis:
            raise_value_error('Duplicate axes given.')
        if ord == 2:
            ret =  _multi_svd_norm(x, row_axis, col_axis, 'amax')
        elif ord == -2:
            ret = _multi_svd_norm(x, row_axis, col_axis, 'amin')
        elif ord == 1:
            if col_axis > row_axis:
                col_axis -= 1
            ret = ops.reduce_sum(abs(x), axis=row_axis).max(axis=col_axis)
        elif ord == inf:
            if row_axis > col_axis:
                row_axis -= 1
            ret = ops.reduce_sum(abs(x), axis=col_axis).max(axis=row_axis)
        elif ord == -1:
            if col_axis > row_axis:
                col_axis -= 1
            ret = ops.reduce_sum(abs(x), axis=row_axis).min(axis=col_axis)
        elif ord == -inf:
            if row_axis > col_axis:
                row_axis -= 1
            ret = ops.reduce_sum(abs(x), axis=col_axis).min(axis=row_axis)
        elif ord in [None, 'fro', 'f']:
            conj = _get_cache_prim(ops.Conj)()
            ret = sqrt(ops.reduce_sum((conj(x) * x), axis=axis))
        elif ord == 'nuc':
            ret = _multi_svd_norm(x, row_axis, col_axis, sum)
        else:
            raise_value_error("Invalid norm order for matrices.")
        if keepdims:
            ret_shape = list(x.shape)
            ret_shape[axis[0]] = 1
            ret_shape[axis[1]] = 1
            ret = ret.reshape(ret_shape)
        return ret
    else:
        raise_value_error("Improper number of dimensions to norm.")

def _multi_svd_norm(x, row_axis, col_axis, op):
    y = moveaxis(x.astype(mstype.float32), (row_axis, col_axis), (-2, -1))
    if op == 'amax':
        result = ops.svd(y, compute_uv=False).max(axis=-1)
    elif op == 'amin':
        result = ops.svd(y, compute_uv=False).min(axis=-1)
    return result

def normalize_axis_index(axis, ndim):
    if axis >= 0 and axis < ndim:
        return axis
    elif axis < 0 and axis >= -ndim:
        return ndim + axis
    else:
        raise_value_error('axis is out of range.')

def moveaxis(x, source, destination):
    perm = [i for i in range(x.ndim)]
    for s, d in zip(source, destination):
        tmp = perm[s]
        perm[s] = perm[d]
        perm[d] = tmp
    perm = tuple(perm)
    return ops.transpose(x, perm)


def clip_list_by_norm(x, max_norm: float, norm_type: float = 2.0, error_if_nonfinite: bool = False):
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

    max_norm = float(max_norm)
    norm_type = float(norm_type)

    if norm_type == inf:
        norms = [grad.abs().max() for grad in x]
        total_norm = norms[0] if len(norms) == 1 else ops.max(ops.stack(norms))
    else:
        total_norm = norm(ops.stack([norm(grad, norm_type) for grad in x]), norm_type)

    if error_if_nonfinite and ops.logical_or(ops.isnan(total_norm), ops.bool_not(ops.isfinite(total_norm))):
        raise(
            f'The total norm of order {norm_type} for inputs from '
            '`parameters` is non-finite, so it cannot be clipped. To disable '
            'this error and scale the inputs by the non-finite norm anyway, '
            'set `error_if_nonfinite=False`')
    clip_coef = max_norm / (total_norm + 1e-6)
    # Note: multiplying by the clamped coef is redundant when the coef is clamped to 1, but doing so
    # avoids a `if clip_coef < 1:` conditional which can require a CPU <=> device synchronization
    # when the inputs do not reside in CPU memory.
    clip_coef_clamped = clip_coef.clip(None, 1.0)
    clip_results = []
    for tensor in x:
        clip_results.append(ops.mul(tensor, clip_coef_clamped))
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


get_clip_by_value = C.MultitypeFuncGraph("get_clip_by_value")
@get_clip_by_value.register("Number", "Number", "Tensor")
def _get_clip_by_value_number(clip_value_min, clip_value_max, x):
    result = clip_by_value(x, clip_value_min, clip_value_max)
    return result


@get_clip_by_value.register("Tensor", "Tensor", "Tensor")
def _get_clip_by_value_tensor(clip_value_min, clip_value_max, x):
    result = clip_by_value(x, clip_value_min, clip_value_max)
    return result


@get_clip_by_value.register("Tensor", "Number", "Tensor")
def _get_clip_by_value_tensor_min(clip_value_min, clip_value_max, x):
    result = clip_by_value(x, clip_value_min, clip_value_max)
    return result


@get_clip_by_value.register("Number", "Tensor", "Tensor")
def _get_clip_by_value_tensor_max(clip_value_min, clip_value_max, x):
    result = clip_by_value(x, clip_value_min, clip_value_max)
    return result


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
    hyper_map = C.HyperMap()
    clip_results = hyper_map(F.partial(get_clip_by_value, clip_value_min, clip_value_max), x)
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
