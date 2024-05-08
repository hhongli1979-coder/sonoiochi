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

from mindspore.ops._primitive_cache import _get_cache_prim
from mindspore.ops.auto_generate.gen_ops_def import *

def cos(x):
    r"""
    Computes cosine of input element-wise.
    
    Refer to :func:`mindspore.ops.cos` for more details.
    
    Inputs:
        - **x** (Tensor) - The input Tensor.
    
    Outputs:
        Tensor, has the same shape as `x`.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> x = Tensor(np.array([0.24, 0.83, 0.31, 0.09]), mindspore.float32)
        >>> output = ops.cos(x)
        >>> print(output)
        [0.971338 0.6748758 0.95233357 0.9959527]
    """
    cos_op = _get_cache_prim(Cos)()
    return cos_op(x)


def div_(x, y):
    r"""
    Computes the quotient of dividing the first input tensor by the second input tensor element-wise.
    
    .. math::
    
    out_{i} = x_{i} / y_{i}
    
    Note:
        - One of the two inputs must be a Tensor, when the two inputs have different shapes,
          they must be able to broadcast to a common shape.
        - The two inputs can not be bool type at the same time,
          [True, Tensor(True, bool\_), Tensor(np.array([True]), bool\_)] are all considered bool type.
        - The two inputs comply with the implicit type conversion rules to make the data types
          consistent.
    
    Inputs:
        - **x** (Union[Tensor, number.Number, bool]) - The first input is a number.Number or
          a bool or a tensor whose data type is
          `number <https://www.mindspore.cn/docs/en/master/api_python/mindspore.html#mindspore.dtype>`_ or
          `bool_ <https://www.mindspore.cn/docs/en/master/api_python/mindspore.html#mindspore.dtype>`_.
        - **y** (Union[Tensor, number.Number, bool]) - The second input, when the first input is a Tensor,
          the second input should be a number.Number or bool value, or a Tensor whose data type is number or bool.
          When the first input is Scalar, the second input must be a Tensor whose data type is number or bool.
    
    Outputs:
        Tensor, the shape is the same as the one of the input `x` , `y` after broadcasting,
        and the data type is the one with higher precision or higher digits among the two inputs.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> # case 1 :has same data type and shape of the two inputs
        >>> x = Tensor(np.array([-4.0, 5.0, 6.0]), mindspore.float32)
        >>> y = Tensor(np.array([3.0, 2.0, 3.0]), mindspore.float32)
        >>> div = ops.div
        >>> output = div(x, y)
        >>> print(output)
        [-1.3333334  2.5        2.        ]
        >>> # case 2 : different data type and shape of the two inputs
        >>> x = Tensor(np.array([-4.0, 5.0, 6.0]), mindspore.float32)
        >>> y = Tensor(2, mindspore.int32)
        >>> output = div(x, y)
        >>> print(output)
        [-2.  2.5  3.]
        >>> print(output.dtype)
        Float32
    """
    div_op = _get_cache_prim(Div)()
    return div_op(x, y)


def erf(x):
    r"""
    Computes the Gauss error function of `input` element-wise.
    
    .. math::
    
        erf(x)=\frac{2} {\sqrt{\pi}} \int\limits_0^{x} e^{-t^{2}} dt
    
    Args:
        input (Tensor): The input tensor of Gaussian error function. Its data type
            must be float16 float32 or float64.
    
    Returns:
        Tensor, has the same shape and dtype as the `input`.
    
    Raises:
        TypeError: If `input` is not a Tensor.
        TypeError: If dtype of `input` is neither float16 float32 or float64.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> x = Tensor(np.array([-1, 0, 1, 2, 3]), mindspore.float32)
        >>> output = ops.erf(x)
        >>> print(output)
        [-0.8427168   0.          0.8427168   0.99530876  0.99997765]
    """
    erf_op = _get_cache_prim(Erf)()
    return erf_op(x)


def exp(x):
    r"""
    Returns exponential of a tensor element-wise.
    
    .. math::
    
       out_i = e^{x_i}
    
    Inputs:
       - **x** (Tensor) - The input tensor.
    
    Outputs:
       Tensor, has the same shape and dtype as the `x`.
    
    Raises:
        TypeError: If `input` is not a Tensor.
    
    Supported Platforms:
       ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
       >>> import mindspore
       >>> import numpy as np
       >>> from mindspore import Tensor, ops
       >>> x = Tensor(np.array([0.0, 1.0, 3.0]), mindspore.float32)
       >>> output = ops.exp(x)
       >>> print(output)
       [ 1.        2.718282 20.085537]
    """
    exp_op = _get_cache_prim(Exp)()
    return exp_op(x)


def greater_equal(x, y):
    r"""
    Given two Tensors, compares them element-wise to check if each element in the first
    Tensor is greater than or equal to the corresponding element in the second Tensor.
    
    Refer to :func:`mindspore.ops.ge` for more details.
    
    Args:
        - **x** (Union[Tensor, Number, bool]) - The first input is a number or
        a bool or a tensor whose data type is number or bool.
        - **y** (Union[Tensor, Number, bool]) - The second input is a number or
        a bool when the first input is a tensor or a tensor whose data type is number or bool.
    
    Returns:
        Tensor, the shape is the same as the one after broadcasting, and the data type is bool.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> x = Tensor(np.array([1, 2, 3]), mindspore.int32)
        >>> y = Tensor(np.array([1, 1, 4]), mindspore.int32)
        >>> greater_equal = ops.greater_equal()
        >>> output = greater_equal(x, y)
        >>> print(output)
        [True True False]
    """
    greater_equal_op = _get_cache_prim(GreaterEqual)()
    return greater_equal_op(x, y)


def less(x, y):
    r"""
    Computes the boolean value of :math:`x < y` element-wise.
    
    Refer to :func:`mindspore.ops.less` for more details.
    
    Inputs:
        - **x** (Union[Tensor, Number, bool]) -  The first input is a number or
        a bool or a tensor whose data type is number or bool.
        - **y** (Union[Tensor, Number, bool]) - The second input is a number or
        a bool when the first input is a tensor, or it can be a tensor whose data type is number or bool.
    
    Outputs:
        Tensor, the shape is the same as the one after broadcasting,and the data type is bool.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> x = Tensor(np.array([1, 2, 3]), mindspore.int32)
        >>> y = Tensor(np.array([1, 1, 4]), mindspore.int32)
        >>> output = ops.less(x, y)
        >>> print(output)
        [False False True]
    """
    less_op = _get_cache_prim(Less)()
    return less_op(x, y)


def masked_fill(input, mask, value):
    r"""
    Fills elements of Tensor with value where mask is True.
    The shapes of `input` and `mask` need to be the same or broadcastable.
    
    Note:
        If `value` is a floating-point number of Python, it will be converted to float32 later by default.
        In this case, if `input` is a float16 Tensor, it will be converted to float32 for calculation,
        and the result type will be converted back to float16 on the CPU and Ascend platforms, which may
        cause the performance penalty. A TypeError may be raised on the GPU platform. Therefore,
        it is recommended that 'value' should use a Tensor with the same dtype as `input`.
    
    Args:
        - **input** (Tensor): The source Tensor whose data type is one of bool, uint8, int8, int16, int32,
                    int64, float16, float32, float64, complex64, complex128.
        - **mask** (Tensor[bool]): The boolean mask.
        - **value** (Union[number, Tensor]): The value to fill in with, which dtype is the same as `input`.
    
    Returns:
        Tensor, has the same type and shape as `input`.
    
    Raises:
        TypeError: If dtype of `mask` is not bool.
        TypeError: If `input` or `mask` is not a Tensor.
        ValueError: If the shapes of `input` and `mask` could not be broadcast.
        TypeError: If dtype of `input` or `value` is not one of bool, uint8, int8, int16, int32,
                int64, float16, float32, float64, complex64, complex128.
        TypeError: If dtype of `value` is different from that of `input`.
        TypeError: If `value` is neither number nor Tensor.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> input = Tensor(np.array([1., 2., 3., 4.]), mindspore.float32)
        >>> mask = Tensor(np.array([True, True, False, True]), mindspore.bool_)
        >>> output = ops.masked_fill(input, mask, 0.5)
        >>> print(output)
    [0.5 0.5 3.  0.5]
    """
    masked_fill_op = _get_cache_prim(MaskedFill)()
    return masked_fill_op(input, mask, value)


def maximum(x, y):
    r"""
    Computes the maximum of input tensors element-wise.
    
    Note:
        - Inputs of `input` and `other` comply with the implicit type conversion rules to make the data types
        consistent.
        - The inputs must be two tensors or one tensor and one scalar.
        - When the inputs are two tensors,
        dtypes of them cannot be bool at the same time, and the shapes of them could be broadcast.
        - When the inputs are one tensor and one scalar,
        the scalar could only be a constant.
        - Broadcasting is supported.
        - If one of the elements being compared is a NaN, then that element is returned.
    
    .. math::
        output_i = \max(input_i, other_i)
    
    Args:
        x (Union[Tensor, Number, bool]): The first input is a number or
            a bool or a tensor whose data type is number or bool.
        y (Union[Tensor, Number, bool]): The second input is a number or
            a bool when the first input is a tensor or a tensor whose data type is number or bool.
    
    Returns:
        Tensor, the shape is the same as the one after broadcasting,
        and the data type is the one with higher precision or higher digits among the two inputs.
    
    Raises:
        TypeError: If `input` and `other` is not one of the following: Tensor, Number, bool.
        ValueError: If `input` and `other` are not the same shape.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> # case 1 : same data type
        >>> x = Tensor(np.array([1.0, 5.0, 3.0]), mindspore.float32)
        >>> y = Tensor(np.array([4.0, 2.0, 6.0]), mindspore.float32)
        >>> output = ops.maximum(x, y)
        >>> print(output)
        [4. 5. 6.]
        >>> # case 2 : different data type
        >>> x = Tensor(np.array([1.0, 5.0, 3.0]), mindspore.int32)
        >>> y = Tensor(np.array([4.0, 2.0, 6.0]), mindspore.float32)
        >>> output = ops.maximum(x, y)
        >>> print(output.dtype)
        Float32
    """
    maximum_op = _get_cache_prim(Maximum)()
    return maximum_op(x, y)


def minimum(x, y):
    r"""
    Computes the minimum of input tensors element-wise.
    
    Refer to :func:`mindspore.ops.minimum` for more details.
    
    Inputs:
        - **x** (Union[Tensor, Number, bool]) - The first input is a number or
            a bool or a tensor whose data type is number or bool.
        - **y** (Union[Tensor, Number, bool]) - The second input is a number or
            a bool when the first input is a tensor or a tensor whose data type is number or bool.
    
    Outputs:
        Tensor, the shape is the same as the one after broadcasting,
        and the data type is the one with higher precision or higher digits among the two inputs.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> # case 1 : same data type
        >>> x = Tensor(np.array([1.0, 5.0, 3.0]), mindspore.float32)
        >>> y = Tensor(np.array([4.0, 2.0, 6.0]), mindspore.float32)
        >>> minimum = ops.Minimum()
        >>> output = minimum(x, y)
        >>> print(output)
        [1. 2. 3.]
        >>> # case 2 : different data type
        >>> x = Tensor(np.array([1.0, 5.0, 3.0]), mindspore.int32)
        >>> y = Tensor(np.array([4.0, 2.0, 6.0]), mindspore.float32)
        >>> output = minimum(x, y)
        >>> print(output.dtype)
        Float32
    """
    minimum_op = _get_cache_prim(Minimum)()
    return minimum_op(x, y)


def mul(x, y):
    r"""
    Multiplies two tensors element-wise.
    
    Refer to :func:`mindspore.ops.mul` for more details.
    
    Note:
        - One of the two inputs must be a Tensor, when the two inputs have different shapes,
          they must be able to broadcast to a common shape.
        - The two inputs can not be bool type at the same time,
          [True, Tensor(True, bool\_), Tensor(np.array([True]), bool\_)] are all considered bool type.
        - The two inputs comply with the implicit type conversion rules to make the data types
          consistent.
    
    Inputs:
        - **x** (Union[Tensor, number.Number, bool]) - The first input is a number.Number or
          a bool or a tensor whose data type is
          `number <https://www.mindspore.cn/docs/en/r2.1/api_python/mindspore.html#mindspore.dtype>`_ or
          `bool_ <https://www.mindspore.cn/docs/en/r2.1/api_python/mindspore.html#mindspore.dtype>`_.
        - **y** (Union[Tensor, number.Number, bool]) - The second input, when the first input is a Tensor,
          the second input should be a number.Number or bool value, or a Tensor whose data type is number or bool.
          When the first input is Scalar, the second input must be a Tensor whose data type is number or bool.
    
    Outputs:
        Tensor, the shape is the same as the one after broadcasting,
        and the data type is the one with higher precision or higher digits among the two inputs.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> x = Tensor(np.array([1.0, 2.0, 3.0]), mindspore.float32)
        >>> y = Tensor(np.array([4.0, 5.0, 6.0]), mindspore.float32)
        >>> mul = ops.Mul()
        >>> output = mul(x, y)
        >>> print(output)
        [ 4. 10. 18.]
    """
    mul_op = _get_cache_prim(Mul)()
    return mul_op(x, y)


def pow(x1, x2):
    r"""
    Calculates the `y` power of each element in `x`.
    
    Refer to :func:`mindspore.ops.pow` for more details.
    
    Inputs:
        - **x** (Union[Tensor, number.Number, bool]) - The first input is a number.Number or
          a bool or a tensor whose data type is
          `number <https://www.mindspore.cn/docs/en/master/api_python/mindspore.html#mindspore.dtype>`_ or
          `bool_ <https://www.mindspore.cn/docs/en/master/api_python/mindspore.html#mindspore.dtype>`_.
        - **y** (Union[Tensor, number.Number, bool]) - The second input, when the first input is a Tensor,
          the second input should be a number.Number or bool value, or a Tensor whose data type is number or bool\_.
          When the first input is Scalar, the second input must be a Tensor whose data type is number or bool\_.
    
    Outputs:
        Tensor, the shape is the same as the one after broadcasting,
        and the data type is the one with higher precision or higher digits among the two inputs.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> x = Tensor(np.array([1.0, 2.0, 4.0]), mindspore.float32)
        >>> y = 3.0
        >>> output = ops.pow(x, y)
        >>> print(output)
        [ 1.  8. 64.]
        >>>
        >>> x = Tensor(np.array([1.0, 2.0, 4.0]), mindspore.float32)
        >>> y = Tensor(np.array([2.0, 4.0, 3.0]), mindspore.float32)
        >>> output = ops.pow(x, y)
        >>> print(output)
        [ 1. 16. 64.]
    """
    pow_op = _get_cache_prim(Pow)()
    return pow_op(x1, x2)


def silu(x):
    r"""
    Computes SiLU (Sigmoid Linear Unit activation function) of input tensors element-wise.
    
    Refer to :func:`mindspore.ops.silu` for more details.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> x = Tensor(np.array([-1, 2, -3, 2, -1]), mindspore.float16)
        >>> output = ops.silu(x)
        >>> print(output)
        [-0.269  1.762  -0.1423  1.762  -0.269]
    """
    silu_op = _get_cache_prim(SiLU)()
    return silu_op(x)


def sin(input):
    r"""
    Computes sine of the input element-wise.
    
    .. math::
    
        output_i = \sin(input_i)
    
    Args:
        input (Tensor): The shape of tensor is
            :math:`(N,*)` where :math:`*` means, any number of additional dimensions.
    
    Returns:
        Tensor, has the same shape and dtype as `input`.
    
    Raises:
        TypeError: If `input` is not a Tensor.
        TypeError: If dtype of `input` is not float16, float32 or float64, complex64, complex128.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> input = Tensor(np.array([0.62, 0.28, 0.43, 0.62]), mindspore.float32)
        >>> output = ops.sin(input)
        >>> print(output)
        [0.5810352 0.27635565 0.41687083 0.5810352]
    """
    sin_op = _get_cache_prim(Sin)()
    return sin_op(input)


def softmax_(logits, axis=-1):
    r"""
    Applies the Softmax operation to the input tensor on the specified axis.
    
    Args:
        logits (Tensor): Tensor of shape :math:`(N, *)`, where :math:`*` means,
            any number of additional dimensions, with float16, float32 or
            float64(CPU, GPU) data type.
        axis (Union[int, tuple]): The axis to perform the Softmax operation.
            Default: ``-1`` .
    
    Returns:
        Tensor, with the same type and shape as the logits.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> logits = Tensor(np.array([1, 2, 3, 4, 5]), mindspore.float32)
        >>> output = ops.softmax_(logits)
        >>> print(output)
        [0.01165623 0.03168492 0.08612854 0.23412167 0.6364086 ]
    """
    softmax_op = _get_cache_prim(Softmax)()
    return softmax_op(logits, axis)


def sqrt_(x):
    r"""
    Returns square root of a tensor element-wise.
    
    Note:
        When there are some negative number, it will return a Tensor whose specific position is nan.
    
    .. math::
    
        out_{i} =  \sqrt{x_{i}}
    
    Args:
        - **x** (Tensor) - The input tensor.
    
    Returns:
        Tensor, has the same shape and data type as the `x`.
    
    Raises:
        TypeError: If `x` is not a Tensor.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> x = Tensor(np.array([1.0, 4.0, 9.0]), mindspore.float32)
        >>> output = ops.sqrt(x)
        >>> print(output)
        [1. 2. 3.]
    """
    sqrt_op = _get_cache_prim(Sqrt)()
    return sqrt_op(x)


def square_(x):
    r"""
    Returns square of a tensor element-wise.
    
    .. math::
    
        out_{i} = (x_{i})^2
    
    Inputs:
        - **x** (Tensor) - The input tensor.
    
    Returns:
        Tensor, has the same shape and dtype as `x`.
    
    Raises:
        TypeError: If `x` is not a Tensor.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> x = Tensor(np.array([1.0, 2.0, 3.0]), mindspore.float32)
        >>> output = ops.square(x)
        >>> print(output)
        [1. 4. 9.]
    """
    square_op = _get_cache_prim(Square)()
    return square_op(x)


def transpose(x, perm):
    r"""
    Permutes the dimensions of the input tensor according to input permutation.
    
    For a 1-D array this has no effect, as a transposed vector is simply the same vector.
    To convert a 1-D array into a 2D column vector please refer the class: mindspore.ops.ExpandDims.
    For a 2-D array, this is a standard matrix transpose. For an n-D array, if axes are given,
    their order indicates how the axes are permuted (see Examples).
    If axes are not provided and a.shape is :math:`(i[0], i[1], ... i[n-2], i[n-1])`,
    then a.transpose().shape is :math:`(i[n-1], i[n-2], ... i[1], i[0])`.
    
    Note:
        On GPU and CPU, if the value of `input_perm` is negative, its actual value is `input_perm[i] + rank(input)`.
        Negative value of `input_perm` is not supported on Ascend.
    
    Args:
        x (Tensor): The shape of tensor is :math:`(x_1, x_2, ..., x_R)`.
        perm (tuple[int]): The permutation to be converted. The elements in `input_perm` are composed of
            the indexes of each dimension of `input`. The length of `input_perm` and the shape of `input` must be
            the same. Only constant value is allowed. Must be in the range [-rank(input), rank(input)).
    
    Returns:
        Tensor, the type of output tensor is the same as `input` and the shape of output tensor is decided by the
        shape of `input` and the value of `input_perm`.
    
    Raises:
        TypeError: If `input_perm` is not a tuple.
        ValueError: If length of shape of `input` is not equal to length of shape of `input_perm`.
        ValueError: If the same element exists in `input_perm`.
    
    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
    
    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> input = Tensor(np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]), mindspore.float32)
        >>> input_perm = (0, 2, 1)
        >>> output = ops.transpose(input, input_perm)
        >>> print(output)
        [[[ 1.  4.]
        [ 2.  5.]
        [ 3.  6.]]
        [[ 7. 10.]
        [ 8. 11.]
        [ 9. 12.]]]
    """
    transpose_op = _get_cache_prim(Transpose)()
    return transpose_op(x, perm)

