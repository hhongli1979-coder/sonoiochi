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

import mindspore as ms
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.ops._primitive_cache import _get_cache_prim

hyper_map = C.HyperMap()
max_op = _get_cache_prim(P.Maximum)()
min_op = _get_cache_prim(P.Minimum)()
cast_op = _get_cache_prim(P.Cast)()
partial_op = _get_cache_prim(P.Partial)()
scalar2tensor_op = _get_cache_prim(P.ScalarToTensor)()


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
          clip_value_min (Union(Tensor, float, int)): The minimum value. `clip_value_min` and `clip_value_max`
                                                     cannot be all None. Default: None.
          clip_value_max (Union(Tensor, float, int)): The maximum value. `clip_value_min` and `clip_value_max`
                                                     cannot be all None. Default: None.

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

    if clip_value_min is None and clip_value_max is None:
        ValueError("At least one of 'clip_value_min' or 'clip_value_max' must not be None")
    if not isinstance(x, ms.Tensor):
        TypeError("Then type of 'x' must be Tensor")
    if not isinstance(clip_value_min, (type(None), ms.Tensor, float, int)):
        TypeError("Then type of 'clip_value_min' must be not one of None, Tensor, float, int.")
    if not isinstance(clip_value_max, (type(None), ms.Tensor, float, int)):
        TypeError("Then type of 'clip_value_max' must be not one of None, Tensor, float, int.")

    if isinstance(clip_value_min, (float, int)):
        clip_value_min = scalar2tensor_op(clip_value_min)
    if isinstance(clip_value_max, (float, int)):
        clip_value_max = scalar2tensor_op(clip_value_max)

    clip_result = x
    if clip_value_min is not None:
        clip_result = max_op(clip_result, cast_op(clip_value_min, x.dtype))
    if clip_value_max is not None:
        clip_result = min_op(clip_result, cast_op(clip_value_max, x.dtype))
    return clip_result


def clip_list_by_value(x, clip_value_min=None, clip_value_max=None):
    r"""
    Clips list of tensors' values to a specified min and max.

    Note:
        `x` should be a tuple or list of tensors. Otherwise, it will raise an error.

    Returns:
          (Union(tuple[Tensor], list[Tensor])), a tuple or a list of clipped Tensor. The data
           type is the one with higher precision or higher digits among the x, `clip_value_min` and `clip_value_max`.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import Tensor, ops
        >>> import numpy as np
        >>> min_value = Tensor(5, mindspore.float32)
        >>> max_value = Tensor(20, mindspore.float32)
        >>> x = Tensor(np.array([[1., 25., 5., 7.], [4., 11., 6., 21.]]), mindspore.float32)
        >>> y = Tensor(np.array([[1., 25., 5., 7.], [4., 11., 6., 21.]]), mindspore.float32)
        >>> output = ops.clip_list_by_value([x,y], min_value, max_value)
        >>> print(output)
        [[[ 5. 20.  5.  7.]
          [ 5. 11.  6. 20.]],
         [[ 5. 20.  5.  7.]
          [ 5. 11.  6. 20.]]]
    """

    if not isinstance(x, (tuple, list)):
        TypeError("The input of 'clip_list_by_value' must be tuple[Tensor] or list[Tensor]")
    def clip_by_value_for_partial(clip_value_min, clip_value_max, x):
        return clip_by_value(x, clip_value_min, clip_value_max)
    clip_results = hyper_map(partial_op(clip_by_value_for_partial, clip_value_min, clip_value_max), x)
    if isinstance(x, tuple):
        clip_results = tuple(clip_results)
    return clip_results


__all__ = [
    'clip_by_value',
    'clip_list_by_value'
]
__all__.sort()
