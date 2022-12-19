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

"""Defines spectral operators with functional form."""

import numpy as np
from mindspore.ops import operations as P
from mindspore.common import dtype as mstype
from mindspore.nn import layer
from mindspore._checkparam import Validator as validator
from .._primitive_cache import _get_cache_prim


def blackman_window(window_length, periodic=True, *, dtype=None):
    r"""
    Blackman window function.

    The input `window_length` is a tensor with datatype int,
    it determines the returned window size. In particular, if `window_length` is equal to `1`,
    the returned window contains a single value `1`.
    Attr `periodic` determines whether the returned window trims off the last duplicate value
    from the symmetric window and is ready to be used as a periodic window with functions.
    Therefore, if attr `periodic` is true, the :math:`N` in formula is in fact :math:`window\_length + 1`.

    .. math::

        w[n] = 0.42 - 0.5 cos(\frac{2\pi n}{N - 1}) + 0.08 cos(\frac{4\pi n}{N - 1})

    where N is the full window size, and n is natural number less than N:[0, 1, ..., N-1].

    Args:
        window_length (Tensor): the size of returned window, with data type int32, int64.
            The input data should be an integer with a value of [0, 1000000].
        periodic (bool, optional): If True, returns a window to be used as periodic function.
            If False, return a symmetric window. Default: True.

    Keyword Args:
        dtype (mindspore.dtype, optional): the desired data type of returned tensor.
            Only float16, float32 and float64 is allowed. Default: None.

    Returns:
        A 1-D tensor of size `window_length` containing the window. Its datatype is set by the attr `dtype`.
        If 'dtype' is None, output datatype is float32.

    Raises:
        TypeError: If `window_length` is not a Tensor.
        TypeError: If `periodic` is not a bool.
        TypeError: If `dtype` is not one of: float16, float32, float64.
        TypeError: If the type of `window_length` is not one of: int32, int64.
        ValueError: If the value range of `window_length` is not [0, 1000000].
        ValueError: If the dimension of `window_length` is not 0.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> window_length = Tensor(10, mindspore.int32)
        >>> output = ops.blackman_window(window_length, periodic=True, dtype=mindspore.float32)
        >>> print(output)
        [-2.9802322e-08  4.0212840e-02  2.0077014e-01  5.0978714e-01
          8.4922993e-01  1.0000000e+00  8.4922981e-01  5.0978690e-01
          2.0077008e-01  4.0212870e-02]
    """
    if dtype is None:
        dtype = mstype.float32

    blackman_window_op = _get_cache_prim(P.BlackmanWindow)(periodic, dtype)
    return blackman_window_op(window_length)


def bartlett_window(window_length, periodic=True, *, dtype=None):
    r"""
    Bartlett window function.

    The input `window_length` is a tensor that datatype must be a integer, which controlling the returned window size.
    In particular, if `window_length` = 1, the returned window contains a single value 1.

    Attr `periodic` determines whether the returned window trims off the last duplicate value from the symmetric
    window and is ready to be used as a periodic window with functions. Therefore, if attr `periodic` is true,
    the "N" in formula is in fact `window_length` + 1.

    .. math::

        w[n] = 1 - \left| \frac{2n}{N-1} - 1 \right| = \begin{cases}
        \frac{2n}{N - 1} & \text{if } 0 \leq n \leq \frac{N - 1}{2} \\
        2 - \frac{2n}{N - 1} & \text{if } \frac{N - 1}{2} < n < N \\
        \end{cases},

        \text{where : N is the full window size.}

    Args:
        window_length (Tensor): The size of returned window, with data type int32, int64.
            The input data should be an integer with a value of [0, 1000000].
        periodic (bool, optional): If True, returns a window to be used as periodic function.
            If False, return a symmetric window. Default: True.

    Keyword Args:
        dtype (mindspore.dtype, optional): The desired datatype of returned tensor.
            Only float16, float32 and float64 are allowed. Default: None.

    Returns:
        A 1-D tensor of size `window_length` containing the window. Its datatype is set by the attr `dtype`.
        If `dtype` is None, output datatype is float32.

    Raises:
        TypeError: If `window_length` is not a Tensor.
        TypeError: If the type of `window_length` is not one of: int32, int64.
        TypeError: If `periodic` is not a bool.
        TypeError: If `dtype` is not one of: float16, float32, float64.
        ValueError: If the value range of `window_length` is not [0, 1000000].
        ValueError: If the dimension of `window_length` is not 0.

    Supported Platforms:
        ``GPU``

    Examples:
        >>> window_length = Tensor(5, mstype.int32)
        >>> output = ops.bartlett_window(window_length, periodic=True, dtype=mstype.float32)
        >>> print(output)
        [0. 0.4 0.8 0.8 0.4]
    """
    if dtype is None:
        dtype = mstype.float32

    bartlett_window_op = _get_cache_prim(P.BartlettWindow)(periodic, dtype)
    return bartlett_window_op(window_length)


def stft(input, n_fft, hop_length=None, win_length=None, window=None, center=True,
         pad_mode="REFLECT", normalized=False, onesided=None, return_complex=None):
    r"""
    The STFT computes the Fourier transform of short overlapping windows of the
    input. This giving frequency components of the signal as they change over
    time. 

    Ignoring the optional batch dimension, this method computes the following expression:

    .. math::
    X[\omega, m] = \sum_{k = 0}^{\text{win_length-1}}%
                            \text{window}[k]\ \text{input}[m \times \text{hop_length} + k]\ %
                            \exp\left(- j \frac{2 \pi \cdot \omega k}{\text{win_length}}\right)

    where :math:`m` is the index of the sliding window, and :math:`\omega` is the frequency
    math:`0 \leq \omega < \text{n\_fft}0≤ω<n_fft` for onesided=False,
    or :math:`0 \leq \omega < \lfloor \text{n_fft} / 2 \rfloor + 1` for oneside=True.

    Args:
        input (Tensor): Time sequence of stft, must be either a 1-D time tensor or a 2-D tensor.
        n_fft (int): The size of Fourier transform.
        hop_length (int, optional): The distance between neighboring sliding window
            frames. Default: None (treated as equal to :math:`n\_fft // 4` ).
        win_length (int, optional): the size of window frame and STFT filter.
            Default: None (treated as equal to `n_fft`).
        window (Tensor, optional): the optional window function.
            Default: None (treated as window of all :math:`1` s).
        center (bool, optional): whether to pad `input` on both sides.
            Default: True.
        pad_mode (string, optional): controls the padding method used when
            `center` is True. Default: ``"REFLECT"``.
        normalized (bool, optional): controls whether to return the normalized STFT results
            Default: False.
        onesided (bool, optional): controls whether to return half of results to
            avoid redundancy for real inputs.
            Default: True for real `input` and `window`, False otherwise.
        return_complex (bool, optional): whether to return a complex tensor, or
            a real tensor with an extra last dimension for the real and
            imaginary components.
            Default: True. return_complex=False has been deprecated.

    Returns:
        - **output** (Tensor) - A tensor containing the STFT result with shape
        :math:`*\times N\times T` , where :math:`*` is the optional batch size of
        `input` , :math:`N` is the number of frequencies where STFT is applied and
        :math:`T` is the total number of frames used.

    Raises:
        TypeError: If `input` is not a tensor.
        ValueError: If `input` have values not specified above.

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import ops
        >>> import numpy as np
        >>> x = ms.Tensor(np.random.rand(2,7192), ms.float32)
        >>> output = ops.stft(n_fft=64, x=x)
        >>> print(output.shape)
        (2, 33, 450, 2)
    """
    dtype = _get_cache_prim(P.DType)()
    def _is_complex(input):
        return dtype(input) in [mstype.complex64, mstype.complex128]

    if hop_length is None:
        hop_length = int(np.floor(n_fft / 4))
    if win_length is None:
        win_length = int(np.floor(n_fft))
    if window is None:
        window = P.Ones()((win_length, ), mstype.float32)
    if onesided is None:
        onesided = (not _is_complex(input)) and (not _is_complex(window))
    if return_complex is None:
        return_complex = True
    if center:
        validator.check_value_type("center", center, [bool], "stft")
        signal_dim = len(input.shape)
        pad = n_fft // 2
        if signal_dim == 1:
            input = layer.Pad(((pad, pad), ), pad_mode)(input)
        elif signal_dim == 2:
            input = layer.Pad(((0, 0), (pad, pad)), pad_mode)(input)
        else:
            raise ValueError(
                f"Expected a 1-D tensor or a 2-D tensor, but got {signal_dim}")
    stft_ = _get_cache_prim(P.STFT)(n_fft, hop_length, win_length, normalized,
                                    onesided, return_complex)
    return stft_(input, window)


def istft(input, n_fft, hop_length=None, win_length=None, window=None, center=True,
          normalized=False, onesided=None, length=None, return_complex=False):
    r"""
    Inverse short time Fourier Transform, which is the inverse of stft.

    It should return the least squares estimation of the original signal.
    The algotithm will check using the NOLA condion (nonzero overlap).

    Important consideration in `window` and `center` so that the envelop created
    by the summation of all the windows is never zero at certain point in time.
    Specially, math:` {\textstyle \sum_{t=-\infty }^{\infty }} \left | w \right | 
    ^{2} \left [ n-t\times hop\_length \right ] \ne 0`

    [1] D. W. Griffin and J. S. Lim, "Signal estimation from modified short-time
    Fourier transform," IEEE Trans. ASSP, vol.32, no.2, pp.236-243, Apr. 1984.
    
    Args:
        input (Tensor): Time sequence of stft, must be either a 1-D time tensor or a 2-D tensor.
        n_fft (int): The size of Fourier transform.
        hop_length (int, optional): The distance between neighboring sliding window
            frames. Default: None (treated as equal to :math:`n\_fft // 4` ).
        win_length (int, optional): The size of window frame and STFT filter.
            Default: None (treated as equal to `n_fft`).
        window (Tensor, optional): The optional window function.
            Default: None (treated as window of all :math:`1` s).
        center (bool, optional): Whether to pad `input` on both sides.
            Default: True.
        normalized (bool, optional): Whether the STFT was normalized.
            Default: False.
        onesided (bool, optional): Whether the STFT was onesided.
            Default: True if :math:`n\_fft \ne fft\_size` , False otherwise.
        length (int, optional): The amount to trim the signal by(i.e. the original signal length).
            Default: whole signal.
        return_complex (bool, optional): whether the output should be complex, or if the input should
            be assumed to derive from a real signal and window. Note that this is incompatible with
            onesided=True. Default: False.

    Returns:
        - **output** (Tensor) - Least squares estimation of the original signal of size (..., signal_length).

    Raises:
        TypeError: If `input` is not a tensor.
        ValueError: If `input` have values not specified above.

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import ops
        >>> import numpy as np
        >>> x = ms.Tensor(np.random.rand(2,7192), ms.float32)
        >>> output = ops.stft(n_fft=64, x=x)
        >>> print(output.shape)
        (2, 33, 450, 2)
    """
    _ones = _get_cache_prim(P.Ones)()

    if hop_length is None:
        hop_length = n_fft >> 2
    if win_length is None:
        win_length = n_fft
    if window is None:
        window = _ones((win_length, ), mstype.float32)
    fft_size = input.shape[-2]
    if onesided is None:
        onesided = bool(n_fft != fft_size)
    if length is None:
        length = -1000

    istft_ = _get_cache_prim(P.ISTFT)(n_fft, hop_length, win_length, center,
                                      normalized, onesided, length,
                                      return_complex)
    return istft_(input, window)


__all__ = [
    'blackman_window',
    'bartlett_window',
    'stft',
    'istft'
]

__all__.sort()
