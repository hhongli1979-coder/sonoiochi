# Copyright 2020 Huawei Technologies Co., Ltd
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

"""Math composite operations."""

from .multitype_ops import _constexpr_utils as const_utils
from ..primitive import constexpr
from .. import operations as P


@constexpr
def get_broadcast_matmul_shape(x_shape, y_shape):
    """get broadcast_matmul shape"""
    x_shape_batch = x_shape[:-2]
    y_shape_batch = y_shape[:-2]
    if x_shape_batch == y_shape_batch:
        return x_shape, y_shape
    x_len = len(x_shape)
    y_len = len(y_shape)
    length = x_len if x_len < y_len else y_len
    broadcast_shape_back = []
    for i in range(-length, -2):
        if x_shape[i] == 1:
            broadcast_shape_back.append(y_shape[i])
        elif y_shape[i] == 1:
            broadcast_shape_back.append(x_shape[i])
        elif x_shape[i] == y_shape[i]:
            broadcast_shape_back.append(x_shape[i])
        else:
            const_utils.raise_value_error("For matmul, the x1_shape and x2_shape can not broadcast.")

    broadcast_shape_front = y_shape[0: y_len - length] if length == x_len else x_shape[0: x_len - length]
    x_broadcast_shape = broadcast_shape_front + tuple(broadcast_shape_back) + x_shape[-2:]
    y_broadcast_shape = broadcast_shape_front + tuple(broadcast_shape_back) + y_shape[-2:]
    return x_broadcast_shape, y_broadcast_shape

def matmul(x1, x2, transpose_x1=False, transpose_x2=False):
    """
    Multiplies matrix `x1` by matrix `x2`.

    The rank of input tensors must be not less than `2`. The none-matrix dimensions(batch) of inputs
    will be broadcasted and must be broadcastable.

    Args:
        x1 (Tensor): The first tensor to be multiplied. The shape of the tensor is :math:`(*A, N, C)`,
            where :math:`*A` represents the batch size of `x1` which can be multidimensional.
            If `transpose_a` is True, its shape should be :math:`(*A, N, C)` after transposing.
        x2 (Tensor): The second tensor to be multiplied. The shape of the tensor is :math:`(*B, C, M)`,
            where :math:`*B` represents the batch size of `x2` which can be multidimensional.
            If `transpose_b` is True, its shape should be :math:`(*B, C, M)` after transposing.
        transpose_x1 (bool): If True, `a` is transposed before multiplication. Default: False.
        transpose_x2 (bool): If True, `b` is transposed before multiplication. Default: False.

    Returns:
        Tensor, the shape of the output tensor is :math:`(*L, N, M)`. :math:`*L` is the batch size after broadcasting.

    Examples:
        >>> input_x1 = Tensor(np.ones(shape=[3, 2, 3]), mindspore.float32)
        >>> input_x2 = Tensor(np.ones(shape=[3, 4]), mindspore.float32)
        >>> output = C.matmul(input_x1, input_x2)
    """

    shape_op = P.Shape()
    matmul_op = P.MatMul(transpose_x1, transpose_x2)
    batch_matmul_op = P.BatchMatMul(transpose_x1, transpose_x2)
    x1_shape = shape_op(x1)
    x2_shape = shape_op(x2)
    if (len(x1_shape) < 2) or (len(x2_shape) < 2):
        const_utils.raise_value_error("For matmul, rank of x1 and x2 should be equal to or greater than 2.")
    x1_last = x1_shape[-2:]
    x2_last = x2_shape[-2:]
    x1_col = x1_last[not transpose_x1]  # x1_col = x1_last[1] if (not transpose_a) else x1_last[0]
    x2_row = x2_last[transpose_x2]  # x2_row = x2_last[0] if (not transpose_b) else x2_last[1]
    const_utils.check_equal(x1_col, x2_row, "The column of matrix dimensions of x1 should be equal to "
                            + "The row of matrix dimensions of x2, but got {} and {}.")

    x1_broadcast_shape, x2_broadcast_shape = get_broadcast_matmul_shape(x1_shape, x2_shape)
    x1_broadcast_to = P.BroadcastTo(x1_broadcast_shape)
    x2_broadcast_to = P.BroadcastTo(x2_broadcast_shape)
    if x1_broadcast_shape != x1_shape:
        x1 = x1_broadcast_to(x1)
    if x2_broadcast_shape != x2_shape:
        x2 = x2_broadcast_to(x2)
    if len(x1_broadcast_shape) == 2:
        matmul_broadcast = matmul_op(x1, x2)
    else:
        matmul_broadcast = batch_matmul_op(x1, x2)
    return matmul_broadcast
