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
from mindspore._checkparam import Validator as validator
from mindspore.ops import operations as P
from mindspore.ops.primitive import constexpr
from mindspore.common import dtype as mstype
from mindspore.common import Tensor
from mindspore._c_expression import Tensor as Tensor_
from .._primitive_cache import _get_cache_prim

dtype_ = P.DType()
expand_dims_ = P.ExpandDims()
transpose_ = P.Transpose()
mul_ = P.Mul()
squeeze0_ = P.Squeeze(0)
dyn_shape_ = P.TensorShape()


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
        ``GPU`` ``CPU``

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


@constexpr
def _check_stft_istft_parameters(n_fft, hop_length, win_length, center,
                                 normalized, onesided, return_complex):
    validator.check_value_type('n_fft', n_fft, [int])
    validator.check_value_type('hop_length', hop_length, [int, None])
    validator.check_value_type('win_length', win_length, [int, None])
    validator.check_value_type('center', center, [bool])
    validator.check_value_type('normalized', normalized, [bool])
    validator.check_value_type('onesided', onesided, [bool, None])
    validator.check_value_type('return_complex', return_complex, [bool, None])


@constexpr
def _check_stft_mode(mode):
    validator.check_string(mode, ["constant", "reflect", "replicate"], 'mode')


@constexpr
def _check_istft_length(length):
    if length is not None:
        validator.check_value_type('length', length, [int])


def stft_pad(input, padding, mode="reflect"):
    _check_stft_mode(mode)
    padv3 = _get_cache_prim(P.PadV3)(mode=mode, paddings_contiguous=True)
    padding_shape = tuple(dyn_shape_(padding).asnumpy())
    input_shape = tuple(dyn_shape_(input).asnumpy())
    is_expand = False
    if mode != "constant":
        if mode == "replicate":
            mode = "edge"
        if padding_shape[0] // 2 + 1 == len(input_shape):
            input = expand_dims_(input, 0)
            is_expand = True
    out = padv3(input, padding, Tensor(0, dtype_(input)))
    if is_expand:
        out = squeeze0_(out)
    return out


def stft(input,
         n_fft,
         hop_length=None,
         win_length=None,
         window=None,
         center=True,
         pad_mode="reflect",
         normalized=False,
         onesided=None,
         return_complex=None):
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
            `center` is True. Default: ``"reflect"``.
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
    _check_stft_istft_parameters(n_fft, hop_length, win_length, center,
                                 normalized, onesided, return_complex)

    def _is_complex(input):
        return dtype_(input) in [mstype.complex64, mstype.complex128]

    def _is_float(input):
        return dtype_(input) in [mstype.float32, mstype.float64]

    if not _is_complex(input) and not _is_float(input):
        raise ValueError(
            f"expected a tensor of floating point or complex values")

    if not isinstance(input, Tensor_):
        raise TypeError(
            f"For 'stft', the type of 'input' must be Tensor, but got {type(input)}."
        )
    if hop_length is None:
        hop_length = int(np.floor(n_fft / 4))
    if win_length is None:
        win_length = int(np.floor(n_fft))
    if window is None:
        ones_type = mstype.float32 if dtype_(input) in [
            mstype.complex64, mstype.float32
        ] else mstype.float64
        window = _get_cache_prim(P.FillV2)()(Tensor([win_length]),
                                             Tensor(1, ones_type))
    if return_complex is None:
        return_complex = True
    if not return_complex:
        raise ValueError(
            f"stft with return_complex=False has been deprecated, which means stft\
        will return complex tensors for all inputs and return_complex=False will raise an error."
        )
    if onesided is None:
        onesided = (not _is_complex(input)) and (not _is_complex(window))

    input_shape = tuple(dyn_shape_(input).asnumpy())
    signal_dim = len(input_shape)
    if signal_dim > 2 or signal_dim < 1:
        raise ValueError(f"expected a 1D or 2D tensor")
    if signal_dim == 1:
        input = expand_dims_(input, 0)
        input_shape = tuple(dyn_shape_(input).asnumpy())
    if center:
        pad = n_fft // 2
        input = stft_pad(input, Tensor([pad, pad]), pad_mode)

    signal_len = input_shape[1]
    if n_fft <= 0 or n_fft > signal_len:
        raise ValueError(
            f"expected 0 < n_fft < {signal_len}, but got n_fft={n_fft}")
    if hop_length <= 0:
        raise ValueError(
            f"expected hop_length > 0, but got hop_length={hop_length}")
    if win_length <= 0 or win_length > n_fft:
        raise ValueError(
            f"expected 0 < win_length < n_fft, but got win_length={win_length}"
        )
    window_shape = tuple(dyn_shape_(window).asnumpy())
    if len(window_shape) != 1 or window_shape[0] != win_length:
        raise ValueError(f"expected a 1D window tensor of size equal to \
            win_length={win_length}, but got window with size {window_shape}")
    if win_length < n_fft:
        left = (n_fft - win_length) // 2
        window = expand_dims_(window, 0)
        window = _get_cache_prim(P.Pad)(
            ((0, 0), (left, n_fft - win_length - left)))(window)
        window = squeeze0_(window)

    # time2col
    input = expand_dims_(expand_dims_(input, 1), 1)
    input = _get_cache_prim(P.Im2Col)((1, n_fft), (1, hop_length), (1, 1),
                                      "CALCULATED", (0, 0))(input)
    input = _get_cache_prim(P.Squeeze)(2)(input)
    input = transpose_(input, (0, 2, 1))  # (batch, n_frames, n_fft)

    # col * window
    input = mul_(input, window)

    # FFT and transpose to get (batch, fft_size, n_frames)
    complex_fft = _is_complex(input)
    norm = "orrtho" if normalized else "backward"
    if complex_fft:
        if onesided:
            raise ValueError(
                f"Cannot have onesided output if window or input is complex")
        fft = _get_cache_prim(P.FFTWithSize)(1, False, False, norm, False)
        input = fft(input)
    else:
        fft = _get_cache_prim(P.FFTWithSize)(1, False, True, norm, onesided)
        input = fft(input)
    input = transpose_(input, (0, 2, 1))  # (batch, fft_size, n_frames)

    if signal_dim == 1:
        input = squeeze0_(input)

    return input


def istft(input,
          n_fft,
          hop_length=None,
          win_length=None,
          window=None,
          center=True,
          normalized=False,
          onesided=None,
          length=None,
          return_complex=False):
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
        input (Tensor): The input tensor. Expected to be output of stft, it's shape should
            be :math:`(channel, fft_size, n_frame)` where the `channel` dimension is optional.
        n_fft (int): The size of Fourier transform.
        hop_length (int, optional): The distance between neighboring sliding window
            frames. Default: None (treated as equal to :math:`n\_fft // 4` ).
        win_length (int, optional): The size of window frame and STFT filter.
            Default: None (treated as equal to `n_fft`).
        window (Tensor, optional): The optional window function.
            Default: None (treated as window of all :math:`1` s).
        center (bool, optional): Whether `input` was padded on both sides so that the t-th
            frame is centered at time :math:`t\timeshop\_length` . Default: True.
        normalized (bool, optional): Whether the STFT was normalized. Default: False.
        onesided (bool, optional): Whether the STFT was onesided.
            Default: True if :math:`n\_fft \ne fft\_size` , False otherwise.
        length (int, optional): The amount to trim the signal by(i.e. the original signal length).
            Default: whole signal length.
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
    def _is_complex(input):
        return dtype_(input) in [mstype.complex64, mstype.complex128]

    _check_stft_istft_parameters(n_fft, hop_length, win_length, center,
                                 normalized, onesided, return_complex)
    _check_istft_length(length)

    if not _is_complex(input):
        raise ValueError(
            f"istft requires a complex-valued input tensor matching the\
            output from stft with return_complex=True.")
    if not isinstance(input, Tensor_):
        raise TypeError(
            f"For 'istft', the type of 'input' must be Tensor, but got {type(input)}."
        )
    if hop_length is None:
        hop_length = int(np.floor(n_fft / 4))
    if win_length is None:
        win_length = int(np.floor(n_fft))
    if window is None:
        ones_type = mstype.float32 if dtype_(input) in [
            mstype.complex64, mstype.float32
        ] else mstype.float64
        window = _get_cache_prim(P.FillV2)()(Tensor([win_length]),
                                             Tensor(1, ones_type))

    input_shape = tuple(dyn_shape_(input).asnumpy())
    window_shape = tuple(dyn_shape_(window).asnumpy())
    input_dim = len(input_shape)
    n_frames = input_shape[input_dim - 1]
    fft_size = input_shape[input_dim - 2]
    expected_output_signal_len = n_fft + hop_length * (n_frames - 1)

    for i in range(input_dim):
        if input_shape[i] == 0:
            raise ValueError(f"input tensor cannot be empty.")
    if input_dim != 3 and input_dim != 2:
        raise ValueError(
            f"expected a tensor with 2 or 3 dimensions, but got {input_dim}")

    onesided = bool(fft_size != n_fft) if onesided is None else onesided
    if onesided:
        if n_fft // 2 + 1 != fft_size:
            raise ValueError(
                f"expected the frequency dimension (2nd to the last) of the \
                input tensor to match n_fft // 2 + 1 when onesided=True, but got {fft_size}."
            )
    else:
        if n_fft != fft_size:
            raise ValueError(
                f"expected the frequency dimension (2nd to the last) of the \
                input tensor to match n_fft when onesided=False, but got {fft_size}."
            )
    if hop_length <= 0:
        raise ValueError(
            f"expected hop_length > 0, but got hop_length={hop_length}")
    if win_length <= 0 or win_length > n_fft:
        raise ValueError(
            f"expected 0 < win_length < n_fft, but got win_length={win_length}"
        )
    if len(window_shape) != 1 or window_shape[0] != win_length:
        raise ValueError(f"expected a 1D window tensor of size equal to \
            win_length={win_length}, but got window with size {window_shape}")

    if win_length < n_fft:
        left = (n_fft - win_length) // 2
        window = expand_dims_(window, 0)
        window = _get_cache_prim(P.Pad)(
            ((0, 0), (left, n_fft - win_length - left)))(window)
        window = squeeze0_(window)

    if input_dim == 2:
        input = expand_dims_(input, 0)
        input_shape = tuple(dyn_shape_(input).asnumpy())
    input = transpose_(input, (0, 2, 1))  # (batch, n_frames, fft_size)

    # IFFT or IRFFT
    norm = "orrtho" if normalized else "backward"
    if return_complex:
        if onesided:
            raise ValueError(
                f"stft cannot have onesided output if window or input is complex"
            )
        input = P.FFTWithSize(1, True, False, norm, False)(input)
    else:
        if _is_complex(window):
            raise ValueError(
                f"Complex windows are incompatible with return_complex=False")
        input = P.FFTWithSize(1, True, True, norm, onesided,
                              input_shape[:2] + (n_fft, ))(input)

    col2im = _get_cache_prim(P.Col2Im)((1, n_fft), (1, 1), (0, 0),
                                       (1, hop_length))
    squeeze_12 = _get_cache_prim(P.Squeeze)((1, 2))
    y_tmp = mul_(input, window)  # (batch, n_frames, n_fft)
    y_tmp = expand_dims_(transpose_(y_tmp, (0, 2, 1)),
                         1)  # (batch, 1, n_fft, n_frames)
    output_size = Tensor([1, expected_output_signal_len])
    y = col2im(y_tmp, output_size)  # (batch, 1, 1, expected_output_signal_len)
    y = squeeze_12(y)  # (batch, expected_output_signal_len)

    pow_ = _get_cache_prim(P.Pow)()
    reshape_ = _get_cache_prim(P.Reshape)()
    window_tmp = reshape_(pow_(window, 2.), (n_fft, 1))
    window_tmp = _get_cache_prim(P.Tile)()(window_tmp, (1, n_frames))
    window_tmp = expand_dims_(expand_dims_(window_tmp, 0),
                              0)  # (1, 1, n_fft, n_frames)
    window_envelop = col2im(
        window_tmp, output_size)  # (1, 1, 1, expected_output_signal_len)
    window_envelop = squeeze_12(
        window_envelop)  # shape: (1, expected_output_signal_len)

    y_shape = tuple(dyn_shape_(y).asnumpy())
    window_envelop_shape = tuple(dyn_shape_(window_envelop).asnumpy())
    assert expected_output_signal_len == y_shape[1]
    assert expected_output_signal_len == window_envelop_shape[1]

    # trim the front padding away if centered
    start = n_fft // 2 if center else 0
    if length is not None:
        end = start + length
    elif center:
        end = expected_output_signal_len - n_fft // 2
    else:
        end = expected_output_signal_len

    strided_slice_ = _get_cache_prim(P.StridedSlice)()
    y = strided_slice_(y, (0, start), (y_shape[0], end), (1, 1))
    window_envelop = strided_slice_(window_envelop, (0, start),
                                    (window_envelop_shape[0], end), (1, 1))

    abs_ = _get_cache_prim(P.Abs)()
    argmin_ = _get_cache_prim(P.ArgMinWithValue)()
    window_envelop_lowest = argmin_(squeeze0_(abs_(window_envelop)))[1] < 1e-11
    if window_envelop_lowest:
        raise ValueError(f"window overlap add min: {window_envelop_lowest}")

    div_ = _get_cache_prim(P.Div)()
    y = div_(y, window_envelop)

    # zero padding if the given lengthOpt is longer than expected
    if end > expected_output_signal_len:
        y = _get_cache_prim(P.Pad)(
            ((0, 0), (0, end - expected_output_signal_len)))(y)

    if input_dim == 2:
        y = squeeze0_(y)

    return y


__all__ = ['blackman_window', 'bartlett_window', 'stft', 'istft']

__all__.sort()
