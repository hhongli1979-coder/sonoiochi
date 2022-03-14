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

"""Operators for function."""

from mindspore.ops.primitive import constexpr
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype


@constexpr
def get_x_shape(x_shape):
    s = 1
    for i in x_shape:
        s = s * i
    return (s,)


def unique(x):
    """
    Returns the unique elements of input tensor and also return a tensor containing the index of each value of input
    tensor corresponding to the output unique tensor.

    The output contains Tensor `y` and Tensor `idx`, the format is probably similar to (`y`, `idx`).
    The shape of Tensor `y` and Tensor `idx` is different in most cases, because Tensor `y` will be deduplicated,
    and the shape of Tensor `idx` is consistent with the input.

    To get the same shape between `idx` and `y`, please ref to :class:'mindspore.ops.UniqueWithPad' operator.

    .. warning::
        This module is in beta.

    Args:
        x (Tensor): The input tensor.
          The shape is :math:`(N,*)` where :math:`*` means, any number of additional dimensions.

    Returns:
        Tuple, containing Tensor objects `(y, idx), `y` is a tensor with the
        same type as `input_x`, and contains the unique elements in `x`, sorted in
        ascending order. `idx` is a tensor containing indices of elements in
        the input corresponding to the output tensor, have the same shape with `input_x`.

    Raises:
        TypeError: If `input_x` is not a Tensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, nn
        >>> from mindspore import ops
        >>> input_x = Tensor(np.array([1, 2, 5, 2]), mindspore.int32)
        >>> output = ops.unique(input_x)
        >>> print(output)
        (Tensor(shape=[3], dtype=Int32, value= [1, 2, 5]), Tensor(shape=[4], dtype=Int32, value= [0, 1, 2, 1]))
        >>> y = output[0]
        >>> print(y)
        [1 2 5]
        >>> idx = output[1]
        >>> print(idx)
        [0 1 2 1]
        >>> # As can be seen from the above, y and idx shape
        >>> # note that for GPU, this operator must be wrapped inside a model, and executed in graph mode.
        >>> class UniqueNet(nn.Cell):
        ...     def __init__(self):
        ...         super(UniqueNet, self).__init__()
        ...
        ...     def construct(self, x):
        ...         output, indices = ops.unique(x)
        ...         return output, indices
        ...
        >>> input_x = Tensor(np.array([1, 2, 5, 2]), mindspore.int32)
        >>> net = UniqueNet()
        >>> output = net(input_x)
        >>> print(output)
        (Tensor(shape=[3], dtype=Int32, value= [1, 2, 5]), Tensor(shape=[4], dtype=Int32, value= [0, 1, 2, 1]))
    """

    unique_op = P.Unique()
    reshape_op = P.Reshape()

    shape_x = x.shape
    length_x = get_x_shape(shape_x)
    x = reshape_op(x, length_x)
    y, idx = unique_op(x)
    idx = reshape_op(idx, shape_x)
    return y, idx


eye_ = P.Eye()
def eye(n, m, t):
    """
    Refer to :class:`mindspore.ops.Eye`.

    .. warning::
        This module is in beta.
    """
    return eye_(n, m, t)

fill_ = P.Fill()
def fill(input_type, input_shape, value):
    """
    Refer to :class:`mindspore.ops.Fill`.

    .. warning::
        This module is in beta.
    """
    return fill_(input_type, input_shape, value)

tile_ = P.Tile()
def tile(input_x, multiples):
    """
    Refer to :class:`mindspore.ops.Tile`.

    .. warning::
        This module is in beta.
    """
    return tile_(input_x, multiples)

size_ = P.Size()
def size(input_x):
    """
    Refer to :class:`mindspore.ops.Size`.

    .. warning::
        This module is in beta.
    """
    return size_(input_x)

ones_like_ = P.OnesLike()
def ones_like(input_x):
    """
    Refer to :class:`mindspore.ops.OnesLike`.

    .. warning::
        This module is in beta.
    """
    return ones_like_(input_x)

shape_ = P.Shape()
def shape(input_x):
    """
    Refer to :class:`mindspore.ops.Shape`.

    .. warning::
        This module is in beta.
    """
    return shape_(input_x)

dyn_shape_ = P.DynamicShape()
def dyn_shape(input_x):
    """
    Refer to :class:`mindspore.ops.DynamicShape`.

    .. warning::
        This module is in beta.
    """
    return dyn_shape_(input_x)

rank_ = P.Rank()
def rank(input_x):
    """
    Refer to :class:`mindspore.ops.Rank`.

    .. warning::
        This module is in beta.
    """
    return rank_(input_x)

reshape_ = P.Reshape()
def reshape(input_x, input_shape):
    """
    Refer to :class:`mindspore.ops.Reshape`.

    .. warning::
        This module is in beta.
    """
    return reshape_(input_x, input_shape)

tensor_slice = P.Slice()
def slice(input_x, input_begin, input_size):
    """
    Refer to :class:`mindspore.ops.Slice`.

    .. warning::
        This module is in beta.
    """
    return tensor_slice(input_x, input_begin, input_size)

strided_slice = P.StridedSlice()

same_type_shape_ = P.SameTypeShape()
def same_type_shape(x, y):
    """
    Refer to :class:`mindspore.ops.SameTypeShape`.

    .. warning::
        This module is in beta.
    """
    return same_type_shape_(x, y)

sort = P.Sort()
tensor_range = P.Range()

scalar_to_array_ = P.ScalarToArray()
def scalar_to_array(input_x):
    """
    Refer to :class:`mindspore.ops.ScalarToArray`.

    .. warning::
        This module is in beta.
    """
    return scalar_to_array_(input_x)

scalar_to_tensor_ = P.ScalarToTensor()
def scalar_to_tensor(input_x, dtype=mstype.float32):
    """
    Refer to :class:`mindspore.ops.ScalarToTensor`.

    .. warning::
        This module is in beta.
    """
    return scalar_to_tensor_(input_x, dtype)

tuple_to_array_ = P.TupleToArray()
def tuple_to_array(input_x):
    """
    Refer to :class:`mindspore.ops.TupleToArray`.

    .. warning::
        This module is in beta.
    """
    return tuple_to_array_(input_x)

expand_dims_ = P.ExpandDims()
def expand_dims(input_x, axis):
    """
    Refer to :class:`mindspore.ops.ExpandDims`.

    .. warning::
        This module is in beta.
    """
    return expand_dims_(input_x, axis)

transpose_ = P.Transpose()
def transpose(input_x, input_perm):
    """
    Refer to :class:`mindspore.ops.Transpose`.

    .. warning::
        This module is in beta.
    """
    return transpose_(input_x, input_perm)

squeeze_ = P.Squeeze()
def squeeze(input_x, axis=()):
    """
    Refer to :class:`mindspore.ops.Squeeze`.

    .. warning::
        This module is in beta.
    """
    return squeeze_(input_x, axis)

scatter_nd_ = P.ScatterNd()
def scatter_nd(indices, updates, shape):
    """
    Refer to :class:`mindspore.ops.ScatterNd`.

    .. warning::
        This module is in beta.
    """
    return scatter_nd_(indices, updates, shape)

gather_ = P.Gather()
def gather(input_params, input_indices, axis):
    """
    Refer to :class:`mindspore.ops.Gather`.

    .. warning::
        This module is in beta.
    """
    return gather_(input_params, input_indices, axis)

gather_d_ = P.GatherD()
def gather_d(x, dim, index):
    """
    Refer to :class:`mindspore.ops.GatherD`.

    .. warning::
        This module is in beta.
    """
    return gather_d_(x, dim, index)

gather_nd_ = P.GatherNd()
def gather_nd(input_x, indices):
    """
    Refer to :class:`mindspore.ops.GatherND`.

    .. warning::
        This module is in beta.
    """
    return gather_nd_(input_x, indices)


scatter_update = P.ScatterUpdate()
tensor_scatter_update = P.TensorScatterUpdate()
scatter_nd_update = P.ScatterNdUpdate()
stack = P.Stack()

__all__ = [
    'unique',
    'eye',
    'fill',
    'fill_',
    'tile',
    'size',
    'ones_like',
    'shape',
    'shape_',
    'dyn_shape',
    'rank',
    'reshape',
    'reshape_',
    'tensor_slice',
    'slice',
    'strided_slice',
    'same_type_shape',
    'sort',
    'tensor_range',
    'scalar_to_array',
    'scalar_to_tensor',
    'tuple_to_array',
    'expand_dims',
    'transpose',
    'squeeze',
    'scatter_nd',
    'gather',
    'gather_d',
    'gather_nd',
    'scatter_update',
    'tensor_scatter_update',
    'scatter_nd_update',
    'stack'
]
__all__.sort()
