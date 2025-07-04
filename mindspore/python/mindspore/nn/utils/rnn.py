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

"""functions for rnn"""

from __future__ import absolute_import, division
# from mindspore import mint
# from mindspore.communication.comm_func import (_check_all_tensors, _check_all_tensor_same_dtype)
from mindspore.ops.function.array_func import full_ext as full
from mindspore.common import Tensor

__all__ = ["pad_sequence"]


def check_all_tensors(tensor_list):
    """check all elements in tensor_list are type of Tensor"""
    if not isinstance(tensor_list, (list, tuple)):
        raise TypeError(f"Expected list or tuple, but got {type(tensor_list)}.")
    for t in tensor_list:
        if not isinstance(t, Tensor):
            raise TypeError(f"Expected tensor, but got {type(t)}")


def check_all_tensor_same_dtype(*tensor_lists):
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


def pad_sequence(sequences, batch_first: bool = False, padding_value: float = 0.0, padding_side: str = "right"):
    r"""
    Pad a list of variable length Tensors with a padding value.

    `pad_sequence` stacks a list of Tensors along a new dimension, and pads them to equal length.
    `sequences` can be list of sequences with size `L x *`,
    where `L` is length of the sequence and `*` is any number of dimensions (including 0).
    If `batch_first` is ``True``, the output is of size `B x T x *`, and `T x B x *` otherwise,
    where `B` is the batch size (the number of elements in sequences), `T` is the length of the longest sequence.

    Args:
        sequences (list[Tensor]) - List of sequences to pad.
        batch_first (bool, optional) - If ``True``, output will be in B x T x * format,
            else output will be in T x B x * format. Default: ``False``.
        padding_value (float, optional) - Value to pad with. Default: ``0.0``.
        padding_side (str, optional) - Side to pad (left or right). Default: ``"right"``.

    Returns:
        Tensor, padded tensor with the same type as the `sequences`.

    Raises:
        TypeError: If tensors in `sequences` are not the same type.
        ValueError: If input sequences are not Tensor.
        ValueError: If `padding_side` not set as ``"left"`` or ``"right"``.
        ValueError: If the dimensions of the input sequences are not set to format `L x *`.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore
        >>> from mindspore import ops, Tensor
        >>> import numpy as np
        >>> input_1 = Tensor(np.array([[0, 1],[1, 2]]), mindspore.float32)
        >>> input_2 = Tensor(np.array([[2, 3]]), mindspore.float32)
        >>> input_3 = Tensor(np.array([[0, 0], [1, 1], [2, 2]]), mindspore.float32)
        >>> output = mindspore.nn.utils.rnn.par_sequence((input_1, input_2, input_3), batch_first=False,
        ...                                               padding_value=8, padding_side='left')
        >>> print(output)
        [[[8. 8.]
          [8. 8.]
          [0. 0.]]
         [[0. 1.]
          [8. 8.]
          [1. 1.]
         [[1. 2.]
          [2. 3.]
          [2. 2]]]
    """
    # _check_all_tensors(sequences)
    # _check_all_tensor_same_dtype(sequences)
    check_all_tensors(sequences)
    check_all_tensor_same_dtype(sequences)

    if padding_side not in ["left", "right"]:
        raise ValueError(f"padding_side must be 'left' or 'right', but got '{padding_side}'.")

    trailing_dims = sequences[0].shape[1:]

    for i, seq in enumerate(sequences):
        if seq.shape[1:] != trailing_dims:
            raise ValueError(
                f"All input sequences must have same dimensions except the L dimension. "
                f"Sequence at index {i} has shape {seq.shape}, "
                f"expected trailing dimensions {trailing_dims}."
            )

    max_len = max(seq.shape[0] for seq in sequences)

    batch_size = len(sequences)
    if batch_first:
        out_shape = (batch_size, max_len) + trailing_dims
    else:
        out_shape = (max_len, batch_size) + trailing_dims

    # output = mint.full(out_shape, fill_value=padding_value, dtype=sequences[0].dtype) #only support ascend
    output = full(out_shape, fill_value=padding_value, dtype=sequences[0].dtype)

    for i, seq in enumerate(sequences):
        seq_len = seq.shape[0]
        if seq_len == 0:
            continue
        if padding_side == "left":
            start = max_len - seq_len
        else:
            start = 0

        if batch_first:
            output[i, start:start + seq_len] = seq
        else:
            output[start:start + seq_len, i] = seq

    return output
