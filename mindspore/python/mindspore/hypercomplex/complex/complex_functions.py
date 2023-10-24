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
"""Complex functions"""
from numpy.fft import fft as np_fft, ifft as np_ifft
import mindspore
from mindspore.common.tensor import Tensor
from mindspore.hypercomplex.utils import get_x_and_y, to_2channel
from mindspore import ops as P


def matmul(z1: Tensor, z2: Tensor) -> Tensor:
    """
    Returns the matrix product of two complex-valued tensors.

    Note:
        Numpy arguments `out`, `casting`, `order`, `subok`, `signature`, and `extobj` are
        not supported.
        The supported dtypes are mindspore.float16, mindspore.float32, and mindspore.complex64

    Args:
        z1 (Tensor): Input tensor, scalar not allowed.
          The last dimension of `z1` must be the same size as the second last dimension of `z2`.
          If data type of `z1` is np.float16 or np.float32, then the shape of the tensor must be
          :math:`(2, *, ..., *)`. And the shape of z1 and z2 could be broadcast.
        z2 (Tensor): Input tensor, scalar not allowed.
          The last dimension of `z1` must be the same size as the second last dimension of `z2`. If data type of `z1`
          is np.float16 or np.float32, then the shape of the tensor must be :math:`(2, *, ..., *)`
          And the shape of z1 and z2 could be broadcast.

    Returns:
        The matrix product of the inputs. If both `z1` and `z2` are 1-d vectors of mindspore.complex64 data type,
        then the return value is a scalar of the same data type. If either of `z1` and `z2` is a tensor of a
        greater than 1 dimension, and both of them are of mindspore.complex64 type, then the return value is a tensor
        of mindspore.complex64 data type as well. In other cases the return value is a tensor of data type
        mindspore.float16 or mindspore.float32 and shape :math:`(2, *, ..., *)`, where '2' denotes the hypercomplexity
        dimension.

    Raises:
        ValueError: If the last dimension of `z1` is not the same size as the
            second-to-last dimension of `z2`, or if a scalar value is passed in.
        ValueError: If the shape of `z1` and `z2` could not broadcast together.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore.hypercomplex.complex import matmul
        >>> from mindspore import Tensor
        >>> # case 1
        >>> z1 = Tensor(np.random.random((2, 3, 4)).astype(np.float32))
        >>> z2 = Tensor(np.random.random((2, 4, 6)).astype(np.float32))
        >>> z = matmul(z1, z2)
        >>> print(z.shape)
        (2, 3, 6)
        >>> print(z.dtype)
        Float32
        >>> # case 2
        >>> z1 = Tensor(np.random.random((3, 4)).astype(np.float32) + 1.j * np.random.random((3, 4)).astype(np.float32))
        >>> z2 = Tensor(np.random.random((3, 4)).astype(np.float32) + 1.j * np.random.random((3, 4)).astype(np.float32))
        >>> z = matmul(z1, z2)
        >>> print(z.shape)
        (3, 6)
        >>> print(z.dtype)
        Complex64
    """
    z1_re, z1_im = get_x_and_y(z1)
    z2_re, z2_im = get_x_and_y(z2)
    m1 = P.matmul(z1_re, z2_re)
    m2 = P.matmul(z1_im, z2_im)
    m3 = P.matmul(z1_re + z1_im, z2_re + z2_im)
    z_re = m1 - m2
    z_im = m3 - m1 - m2
    z = to_2channel(z_re, z_im, mindspore.complex64) if z1.dtype == mindspore.complex64 \
        and z2.dtype == mindspore.complex64 else to_2channel(z_re, z_im)
    return z


def exp(z: Tensor) -> Tensor:
    r"""
    Returns exponential of a tensor element-wise.

    .. math::
        out_i = e^{x_i}

    Args:
        z (Tensor): Input tensor of type mindspore.float16, mindspore.float32, or mindspore.complex64.
          The rank of `z` must be in [0, 7] inclusively. If data type of `z` is np.float16 or np.float32, then the 0th
          dimension of its shape must be equal to 2.

    Returns:
        Tensor of the same shape and dtype as the `z`.

    Raises:
        TypeError: If `z` is not a Tensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore.hypercomplex.complex import exp
        >>> from mindspore import Tensor
        >>> # case 1
        >>> z = Tensor(np.array([[1.0, 2.0, 3.0], [-1.0, 1.0, 2.0]]), mindspore.float32)
        >>> print(exp(z))
        [[ 1.4686939  3.9923239 -8.358532 ]
         [-2.2873552  6.2176766 18.263727 ]]
        >>> # case 2
        >>> z = Tensor(np.array([1.0-1.0j, 2.0+1.0j, 3.0+2.0j]), mindspore.complex64)
        >>> print(exp(z))
        [ 1.4686939 -2.2873552j  3.9923239 +6.2176766j -8.358532 +18.263727j ]
    """
    if z.dtype == mindspore.complex64:
        return P.exp(z)
    z_re, z_im = get_x_and_y(z)
    z_new = to_2channel(z_re, z_im, mindspore.complex64)
    out = P.exp(z_new)
    out_x, out_y = get_x_and_y(out)
    return to_2channel(out_x, out_y)


def fft(z: Tensor,
        n: int = None,
        axis: int = -1,
        norm: str = None) -> Tensor:
    r"""
    Compute the one-dimensional discrete Fourier Transform of a complex-valued input tensor.

    This function computes the one-dimensional n-point discrete Fourier Transform (DFT) with the efficient
    Fast Fourier Transform (FFT) algorithm [CT].

    Args:
        z (Tensor): Input tensor of type mindspore.float16, mindspore.float32, or mindspore.complex64.
          If data type of `z` is mindspore.float16 or mindspore.float32, then the 0th dimension of its shape must be
          equal to 2.
        n (int): Length of the transformed axis of the output. If n is smaller than the length of the input,
          the input is cropped. If it is larger, the input is padded with zeros. If n is not given, the length
          of the input along the axis specified by axis is used. Default: None
        axis (int): Axis over which to compute the FFT. If not given, the last axis is used. Default: -1.
        norm (str): Normalization mode. If set, must be one of 'backward', 'ortho', 'forward'. Indicates
          which direction of the forward/backward pair of transforms is scaled and with what normalization factor.
          Default: 'backward'.

    Returns:
        Tensor of the same shape as the `z`. The data type is doubled precision of `z`. For example, if `z` is of
        mindspore.complex64, then the output is of mindspore.complex128 data type.

    Raises:
        TypeError: If `z` is not a Tensor.
        TypeError: If data type of `z` is not any of mindspore.float16, mindspore.float32, or mindspore.complex64.
        IndexError: If axis is not a valid axis of `z`.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore.hypercomplex.complex import fft
        >>> from mindspore import Tensor
        >>> # case 1
        >>> z = Tensor(np.array([[1.0, 2.0, 3.0], [-1.0, 1.0, 2.0]]), mindspore.float32)
        >>> out = fft(z)
        >>> print(out.dtype)
        Float64
        >>> print(out.shape)
        (2, 3)
        >>> print(out)
        [[ 6.        -2.3660254 -0.6339746]
         [ 2.        -1.6339746 -3.3660254]]
        >>> # case 2
        >>> z = Tensor(np.array([1.0-1.0j, 2.0+1.0j, 3.0+2.0j]), mindspore.complex64)
        >>> out = fft(z)
        >>> print(out.dtype)
        Complex128
        >>> print(out)
        [ 6.       +2.j        -2.3660254-1.6339746j -0.6339746-3.3660254j]
    """
    z_re, z_im = get_x_and_y(z)
    fft_z_re = Tensor(np_fft(z_re, n, axis, norm))
    fft_z_im = Tensor(np_fft(z_im, n, axis, norm))
    fft_z_re_re, fft_z_re_im = get_x_and_y(fft_z_re)
    fft_z_im_re, fft_z_im_im = get_x_and_y(fft_z_im)
    out_x = fft_z_re_re - fft_z_im_im
    out_y = fft_z_re_im + fft_z_im_re
    if z.dtype in [mindspore.complex64, mindspore.complex128]:
        dtype = mindspore.complex128
    elif z.dtype == mindspore.float32:
        dtype = mindspore.float64
    elif z.dtype == mindspore.float16:
        dtype = mindspore.float32
    else:
        raise TypeError(f'only float16, float32 and complex64 types are supported, but got z.dtype = {z.dtype}')
    return to_2channel(out_x, out_y, dtype)


def ifft(z: Tensor,
         n: int = None,
         axis: int = -1,
         norm: str = None) -> Tensor:
    r"""
    Compute the one-dimensional inverse discrete Fourier Transform.

    This function computes the inverse of the one-dimensional n-point discrete Fourier transform computed by fft.
    In other words, ifft(fft(z)) == z to within numerical accuracy.

    The input should be ordered in the same way as is returned by fft, i.e.,

    z[0] should contain the zero frequency term,

    z[1:n//2] should contain the positive-frequency terms,

    z[n//2 + 1:] should contain the negative-frequency terms, in increasing order starting from the most negative
    frequency.

    For an even number of input points, z[n//2] represents the sum of the values at the positive and negative
    Nyquist frequencies, as the two are aliased together.

    Args:
        z (Tensor): Input tensor of type mindspore.float16, mindspore.float32, or mindspore.complex64.
          If data type of `z` is mindspore.float32 or mindspore.float64, then the 0th dimension of its shape must be
          equal to 2.
        n (int): Length of the transformed axis of the output. If n is smaller than the length of the input,
          the input is cropped. If it is larger, the input is padded with zeros. If n is not given, the length
          of the input along the axis specified by axis is used. Default: None
        axis (int): Axis over which to compute the inverse DFT. If not given, the last axis is used. Default: -1.
        norm (str): Normalization mode. If set, must be one of 'backward', 'ortho', 'forward'. Indicates
          which direction of the forward/backward pair of transforms is scaled and with what normalization factor.
          Default: 'backward'.

    Returns:
        Tensor of the same shape as the `z`. The data type is doubled precision of `z`. For example, if `z` is of
        mindspore.complex64, then the output is of mindspore.complex128 data type.

    Raises:
        TypeError: If `z` is not a Tensor.
        TypeError: If data type of `z` is not any of mindspore.float16, mindspore.float32, or mindspore.complex64.
        IndexError: If axis is not a valid axis of `z`.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore.hypercomplex.complex import ifft
        >>> from mindspore import Tensor
        >>> # case 1
        >>> z = Tensor(np.array([[1.0, 2.0, 3.0], [-1.0, 1.0, 2.0]]), mindspore.float32)
        >>> out = ifft(z)
        >>> print(out.dtype)
        Float64
        >>> print(out.shape)
        (2, 3)
        >>> print(out)
        [[ 6.        -2.3660254 -0.6339746]
         [ 2.        -1.6339746 -3.3660254]]
        >>> # case 2
        >>> z = Tensor(np.array([1.0-1.0j, 2.0+1.0j, 3.0+2.0j]), mindspore.complex64)
        >>> out = ifft(z)
        >>> print(out.dtype)
        Complex128
        >>> print(out)
        [ 6.       +2.j        -2.3660254-1.6339746j -0.6339746-3.3660254j]
    """
    z_re, z_im = get_x_and_y(z)
    ifft_z_re = Tensor(np_ifft(z_re, n, axis, norm))
    ifft_z_im = Tensor(np_ifft(z_im, n, axis, norm))
    ifft_z_re_re, ifft_z_re_im = get_x_and_y(ifft_z_re)
    ifft_z_im_re, ifft_z_im_im = get_x_and_y(ifft_z_im)
    out_x = ifft_z_re_re - ifft_z_im_im
    out_y = ifft_z_re_im + ifft_z_im_re
    if z.dtype in [mindspore.complex64, mindspore.complex128]:
        dtype = mindspore.complex128
    elif z.dtype == mindspore.float32:
        dtype = mindspore.float64
    elif z.dtype == mindspore.float16:
        dtype = mindspore.float32
    else:
        raise TypeError(f'only float16, float32 and complex64 types are supported, but got z.dtype = {z.dtype}')
    return to_2channel(out_x, out_y, dtype)
