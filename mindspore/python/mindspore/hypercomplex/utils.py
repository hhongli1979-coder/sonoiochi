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
"""Utils"""
from typing import Tuple, Union
import mindspore
from mindspore import ops as P, Tensor

to_complex = P.Complex()
get_real = P.Real()
get_imag = P.Imag()


def get_x_and_y(tensor):
    """Split hypercomplex-valued tensor into real and imaginary parts"""
    if tensor.dtype in [mindspore.complex64, mindspore.complex128]:
        return get_real(tensor), get_imag(tensor)
    return P.unstack(tensor, 0)


def to_2channel(real, imag, dtype=None):
    """Combine real and imaginary data to a hypercomplex-valued tensor"""
    if dtype is not None and dtype in [mindspore.complex64, mindspore.complex128]:
        return to_complex(real, imag)
    if dtype is not None and (dtype != real.dtype or dtype != imag.dtype):
        raise ValueError("dtype must match with data type of the input tensors, but got: "
                         f"dtype={dtype}, real.dtype={real.dtype}, imag.dtype={imag.dtype}")
    real = P.expand_dims(real, 0)
    imag = P.expand_dims(imag, 0)
    return P.concat((real, imag), 0)


_size_1_t = Union[int, Tuple[int]]
_size_2_t = Union[int, Tuple[int, int]]
_size_3_t = Union[int, Tuple[int, int, int]]
_size_any_t = Union[int, Tuple[int, ...]]


def conv1d_real(inputs: Tensor,
                weight: Tensor,
                stride: _size_1_t = 1,
                pad_mode: str = 'valid',
                padding: _size_1_t = 0,
                dilation: _size_1_t = 1,
                group: int = 1) -> Tensor:
    """Implements real-valued conv1d using conv2d as a basis, because older versions of Mindspore do not have conv1d"""
    x = P.expand_dims(inputs, 2)
    if isinstance(padding, tuple):
        padding_2d = (0, 0, padding[0], padding[0])
    elif isinstance(padding, int):
        padding_2d = (0, 0, padding, padding)
    else:
        raise TypeError(
            f'When expanding padding, the type must be integer or tuple[int], but got {type(padding)}'
        )

    if isinstance(stride, tuple):
        stride_2d = (1, stride[0])
    elif isinstance(stride, int):
        stride_2d = (1, stride)
    else:
        raise TypeError(
            f'When expanding stride, the type must be integer or tuple[int], but got {type(stride)}'
        )

    if isinstance(dilation, tuple):
        dilation_2d = (1, dilation[0])
    elif isinstance(dilation, int):
        dilation_2d = (1, dilation)
    else:
        raise TypeError(
            f'When expanding dilation, the type must be integer or tuple[int], but got {type(dilation)}'
        )

    out = P.conv2d(x, weight, pad_mode, padding_2d, stride_2d, dilation_2d, group)
    return P.squeeze(out, 2)
