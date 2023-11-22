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

"""

Math Operators with better performance

"""

from mindspore.ops import auto_generate as P

# define Primitive global variables


def baddbmm(input, batch1, batch2, beta=1, alpha=1):
    r"""
    The result is the sum of the input and a batch matrix-matrix product of matrices in batch1 and batch2.
    The formula is defined as follows:

    .. math::
        \text{out}_{i} = \beta \text{input}_{i} + \alpha (\text{batch1}_{i} \mathbin{@} \text{batch2}_{i})

    Args:
        input (Tensor): The input Tensor. When batch1 is a :math:`(C, W, T)` Tensor and batch2 is a
            :math:`(C, T, H)` Tensor, input must be broadcastable with :math:`(C, W, H)` Tensor.
        batch1 (Tensor): :math:`batch1` in the above formula. Must be 3-D Tensor, dtype is same as input.
        batch2 (Tensor): :math:`batch2` in the above formula. Must be 3-D Tensor, dtype is same as input.
        beta (Union[float, int], optional): multiplier for input. Default: ``1`` .
        alpha (Union[float, int], optional): multiplier for :math:`batch1 @ batch2`. Default: ``1`` .
            Arguments beta and alpha must be integers when inputs of type not FloatTensor, otherwise they should
            be a real number.

    Returns:
        Tensor, has the same dtype as input, shape will be :math:`(C, W, H)`.

    Raises:
        TypeError: The type of `input`, `batch1`, `batch2` is not Tensor.
        TypeError: The types of `input`, `batch1`, `batch2` are different.
        TypeError: For inputs of type FloatTensor or DoubleTensor, \
                    arguments beta and alpha not be real numbers, otherwise not be integers.
        TypeError: For Baddbmm, attributes alpha and beta are not real numbers
        ValueError: If `batch1` and `batch2` are not 3-D tensors.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore import Tensor, ops
        >>> input = Tensor(np.ones([1, 3, 3]).astype(np.float32))
        >>> batch1 = Tensor(np.ones([1, 3, 4]).astype(np.float32))
        >>> batch2 = Tensor(np.ones([1, 4, 3]).astype(np.float32))
        >>> output = ops.baddbmm(input, batch1, batch2)
        >>> print(output)
        [[[5. 5. 5.]
          [5. 5. 5.]
          [5. 5. 5.]]]
    """
    return P.baddbmm(input, batch1, batch2, beta, alpha)


def bmm(input, mat2):
    r"""
    Computes matrix multiplication between two tensors by batch.

    .. math::

        \text{output}[..., :, :] = \text{matrix}(input_x[..., :, :]) * \text{matrix}(mat2[..., :, :])

    The dim of `input_x` can not be less than `3` and the dim of `mat2` can not be less than `2`.

    Args:
        input_x (Tensor): The first tensor to be multiplied. The shape of the tensor is :math:`(*B, N, C)`,
            where :math:`*B` represents the batch size which can be multidimensional, :math:`N` and :math:`C` are the
            size of the last two dimensions.
        mat2 (Tensor): The second tensor to be multiplied. The shape of the tensor is :math:`(*B, C, M)`.

    Returns:
        Tensor, the shape of the output tensor is :math:`(*B, N, M)`.

    Raises:
        ValueError: If dim of `input_x` is less than `3` or dim of `mat2` is less than `2`.
        ValueError: If the length of the third dim of `input_x` is not equal to
            the length of the second dim of `mat2`.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import Tensor, ops
        >>> import numpy as np
        >>> input_x = Tensor(np.arange(24).reshape((2, 4, 1, 3)), ms.float32)
        >>> mat2 = Tensor(np.arange(72).reshape((2, 4, 3, 3)), ms.float32)
        >>> output = ops.bmm(input_x, mat2)
        >>> print(output)
        [[[[  15.   18.   21.]]
          [[ 150.  162.  174.]]
          [[ 447.  468.  489.]]
          [[ 906.  936.  966.]]]
         [[[1527. 1566. 1605.]]
          [[2310. 2358. 2406.]]
          [[3255. 3312. 3369.]]
          [[4362. 4428. 4494.]]]]

    """
    return P.bmm(input, mat2)


def broadcast_to(input, shape):
    r"""
    None
    """
    return P.broadcast_to_ext(input, shape)


def cat(input, dim):
    r"""
    Connect input tensors along with the given dim.

  The input data is a tuple or a list of tensors. These tensors have the same rank :math:`R`.
  Set the given dim as :math:`m`, and :math:`0 \le m < R`. Set the number of input tensors as :math:`N`.
  For the :math:`i`-th tensor :math:`t_i`, it has the shape of :math:`(x_1, x_2, ..., x_{mi}, ..., x_R)`.
  :math:`x_{mi}` is the :math:`m`-th dimension of the :math:`t_i`. Then, the shape of the output tensor is

  .. math::
  
  (x_1, x_2, ..., \sum_{i=1}^Nx_{mi}, ..., x_R)

Args:
  tensors (Union[tuple, list]): A tuple or a list of input tensors.
    Suppose there are two tensors in this tuple or list, namely t1 and t2.
    To perform `concat` in the dim 0 direction, except for the :math:`0`-th dim,
    all other dimensions should be equal, that is,
    :math:`t1.shape[1] = t2.shape[1], t1.shape[2] = t2.shape[2], ..., t1.shape[R-1] = t2.shape[R-1]`,
    where :math:`R` represents the rank of tensor.
  dim (int): The specified dim, whose value is in range :math:`[-R, R)`. Default: ``0`` .

Returns:
  Tensor, the shape is :math:`(x_1, x_2, ..., \sum_{i=1}^Nx_{mi}, ..., x_R)`.
  The data type is the same with `tensors`.

Raises:
  TypeError: If `dim` is not an int.
  ValueError: If `tensors` have different dimension of tensor.
  ValueError: If `dim` not in range :math:`[-R, R)`.
  RuntimeError: If tensor's shape in `tensors` except for `dim` are different.

Supported Platforms:
  ``Ascend`` ``GPU`` ``CPU``

Examples:
  >>> import mindspore
  >>> import numpy as np
  >>> from mindspore import Tensor, ops
  >>> input_x1 = Tensor(np.array([[0, 1], [2, 1]]).astype(np.float32))
  >>> input_x2 = Tensor(np.array([[0, 1], [2, 1]]).astype(np.float32))
  >>> output = ops.cat((input_x1, input_x2))
  >>> print(output)
  [[0. 1.]
   [2. 1.]
   [0. 1.]
   [2. 1.]]
  >>> output = ops.cat((input_x1, input_x2), 1)
  >>> print(output)
  [[0. 1. 0. 1.]
   [2. 1. 2. 1.]]

    """
    return P.cat(input, dim)


def cast(input, type):
    r"""
    Returns a tensor with the new specified data type.

Note:
  When converting complex numbers to boolean type, the imaginary part of the complex number is not
  taken into account. As long as the real part is non-zero, it returns True; otherwise, it returns False.

Inputs:
  - **input_x** (Union[Tensor, Number]) - The shape of tensor is :math:`(x_1, x_2, ..., x_R)`.
   The tensor to be cast.
  - **type** (dtype.Number) - The valid data type of the output tensor. Only constant value is allowed.

Outputs:
  Tensor, the shape of tensor is the same as `input_x`, :math:`(x_1, x_2, ..., x_R)`.

Raises:
  TypeError: If `input_x` is neither Tensor nor Number.
  TypeError: If `type` is not a Number.

Supported Platforms:
  ``Ascend`` ``GPU`` ``CPU``

Examples:
  >>> import mindspore
  >>> import numpy as np
  >>> from mindspore import Tensor, ops
  >>> input_np = np.random.randn(2, 3, 4, 5).astype(np.float32)
  >>> input_x = Tensor(input_np)
  >>> type_dst = mindspore.int32
  >>> cast = ops.Cast()
  >>> output = cast(input_x, type_dst)
  >>> print(output.dtype)
  Int32
  >>> print(output.shape)
  (2, 3, 4, 5)

    """
    return P.cast(input, type)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    r"""
    Applies a 2D convolution over an input tensor. The input tenor is typically of
shape :math:`(N, C_{in}, H_{in}, W_{in})`, where :math:`N` is batch size, :math:`C` is
channel number, :math:`H` is feature height, :math:`W` is feature width.

The output is calculated based on formula:

.. math::

    \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) +
    \sum_{k = 0}^{C_{in} - 1} \text{ccor}({\text{weight}(C_{\text{out}_j}, k), \text{X}(N_i, k)})

where :math:`bias` is the output channel bias, :math:`ccor` is
the `cross-correlation <https://en.wikipedia.org/wiki/Cross-correlation>`_,
, :math:`weight` is the convolution kernel value and :math:`X` represents the input feature map.

Here are the indices' meanings:
- :math:`i` corresponds to the batch number, ranging from 0 to N-1, where N is the batch size of the input.

- :math:`j` corresponds to the output channel, ranging from 0 to C_{out}-1, where C_{out} is the number of
output channels, which is also equal to the number of kernels.

- :math:`k` corresponds to the input channel, ranging from 0 to C_{in}-1, where C_{in} is the number of
input channels, which is also equal to the number of channels in the convolutional kernels.

Therefore, in the above formula, :math:`{bias}(C_{out_j})` represents the bias of the :math:`j`-th
output channel, :math:`{weight}(C_{out_j}, k)` represents the slice of the :math:`j`-th convolutional
kernel in the :math:`k`-th channel, and :math:`{X}(N_i, k)` represents the slice of the :math:`k`-th input
channel in the :math:`i`-th batch of the input feature map.

The shape of the convolutional kernel is given by :math:`(kernel\_size[0], kernel\_size[1])`,
where :math:`kernel\_size[0]` and :math:`kernel\_size[1]` are the height and width of the kernel, respectively.
If we consider the input and output channels as well as the `group` parameter, the complete kernel shape
will be :math:`(C_{out}, C_{in} / \text{group}, \text{kernel_size[0]}, \text{kernel_size[1]})`,
where `group` is the number of groups dividing `x`'s input channel when applying group convolution.

For more details about convolution layer, please refer to `Gradient Based Learning Applied to Document Recognition
<http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf>`_ and
`ConvNets <http://cs231n.github.io/convolutional-networks/>`_.

Note:
    On Ascend platform, only group convolution in depthwise convolution scenarios is supported.
    That is, when `groups>1`, condition `C_{in}` = `C_{out}` = `groups` must be satisfied.

Args:
    input (Tensor): Tensor of shape :math:`(N, C_{in}, H_{in}, W_{in})`.
    weight (Tensor): Tensor of shape
        :math:`(N, C_{in} / \text{groups}, \text{kernel_size[0]}, \text{kernel_size[1]})`, then the size of kernel
        is :math:`(\text{kernel_size[0]}, \text{kernel_size[1]})`.
    bias (Tensor, optional): Bias Tensor with shape :math:`(C_{out})`.
        When bias is ``None`` , zeros will be used. Default: ``None`` .
    stride (Union(int, tuple[int]), optional): The distance of kernel moving, an int number that represents
        the height and width of movement are both strides, or a tuple of two int numbers that
        represent height and width of movement respectively. Default: ``1`` .
    padding (Union(int, tuple[int], list[int]), optional): Implicit paddings on both sides of the input `x`.
        If `padding` is one integer, the paddings of top, bottom, left and right are the same, equal to padding.
        If `padding` is a tuple/list with 2 integers, the padding of top adn bottom is padding[0],
        and the padding of left and right is padding[1]. Default: ``0`` .
    dilation (Union(int, tuple[int]), optional): Gaps between kernel elements.The data type is int or a tuple of
        2 integers. Specifies the dilation rate to use for dilated convolution. If set to be :math:`k > 1`,
        there will be :math:`k - 1` pixels skipped for each sampling location. Its value must
        be greater than or equal to 1 and bounded by the height and width of the input `x`. Default: ``1`` .
    groups (int, optional): Splits `input` into groups. Default: ``1`` .

Returns:
    Tensor, the value that applied 2D convolution. The shape is :math:`(N, C_{out}, H_{out}, W_{out})`.


Raises:
    TypeError: If `stride`, `padding` or `dilation` is neither an int nor a tuple.
    TypeError: `groups` is not an int.
    TypeError: If `bias` is not a Tensor.
    ValueError: If  the shape of `bias` is not :math:`C_{out}` .
    ValueError: If `stride` or `dilation` is less than 1.
    ValueError: If `padding` is a tuple/list whose length is not equal to 2.

Supported Platforms:
    ``Ascend`` ``GPU``

Examples:
    >>> import mindspore
    >>> import numpy as np
    >>> from mindspore import Tensor, ops
    >>> x = Tensor(np.ones([10, 32, 32, 32]), mindspore.float32)
    >>> weight = Tensor(np.ones([32, 32, 3, 3]), mindspore.float32)
    >>> output = ops.conv2d(x, weight)
    >>> print(output.shape)
    (10, 32, 30, 30)

    """
    return P.conv2d_ext(input, weight, bias, stride, padding, dilation, groups)


def cos(input):
    r"""
    None
    """
    return P.cos(input)


def div(input, other):
    r"""
    Divides the first input tensor by the second input tensor in floating-point type element-wise.

Note:
    - One of the two inputs must be a Tensor, when the two inputs have different shapes,
      they must be able to broadcast to a common shape.
    - The two inputs can not be bool type at the same time,
      [True, Tensor(True, bool\_), Tensor(np.array([True]), bool\_)] are all considered bool type.
    - The two inputs comply with the implicit type conversion rules to make the data types
      consistent.

.. math::

    out_{i} = input_{i} / other_{i}

Args:
    input (Union[Tensor, Number, bool]): The first input is a number or
        a bool or a tensor whose data type is number or bool.
    other (Union[Tensor, Number, bool]): The second input is a number or
        a bool when the first input is a tensor or a tensor whose data type is number or bool.

Keyword Args:
    rounding_mode (str, optional): Type of rounding applied to the result. Default: ``None`` .
        Three types are defined as,

        - None: Default behavior, which is the same as true division in Python or `true_divide` in NumPy.

        - "floor": Rounds the division of the inputs down, which is the same as floor division in Python
          or `floor_divide` in NumPy.

        - "trunc": Rounds the division of the inputs towards zero, which is the same as C-style integer division.

Returns:
    Tensor, the shape is the same as the one after broadcasting,
    and the data type is the one with higher precision or higher digits among the two inputs.

Raises:
    TypeError: If `input` and `other` is not one of the following: Tensor, Number, bool.
    ValueError: If `rounding_mode` value is not None, "floor" or "trunc".

Supported Platforms:
    ``Ascend`` ``GPU`` ``CPU``

Examples:
    >>> import mindspore
    >>> import numpy as np
    >>> from mindspore import Tensor, ops
    >>> x = Tensor(np.array([1.0, 2.0, 3.0]), mindspore.float32)
    >>> y = Tensor(np.array([4.0, 5.0, 6.0]), mindspore.float32)
    >>> output = ops.div(x, y)
    >>> print(output)
    [0.25 0.4 0.5]

    """
    return P.div(input, other)


def erf(x):
    r"""
    None
    """
    return P.erf(x)


def exp(x):
    r"""
    None
    """
    return P.exp(x)


def gather(input, dim, index):
    r"""
    None
    """
    return P.gather_ext(input, dim, index)


def greater_equal(input, other):
    r"""
    Given two Tensors, compares them element-wise to check if each element in the first
Tensor is greater than or equal to the corresponding element in the second Tensor.

Refer to :func:`mindspore.ops.ge` for more details.

Inputs:
    - **x** (Union[Tensor, Number, bool]) - The first input is a number or
    a bool or a tensor whose data type is number or bool.
    - **y** (Union[Tensor, Number, bool]) - The second input is a number or
    a bool when the first input is a tensor or a tensor whose data type is number or bool.

Outputs:
    Tensor, the shape is the same as the one after broadcasting, and the data type is bool.

Supported Platforms:
    ``Ascend`` ``GPU`` ``CPU``

Examples:
    >>> import mindspore
    >>> import numpy as np
    >>> from mindspore import Tensor, ops
    >>> x = Tensor(np.array([1, 2, 3]), mindspore.int32)
    >>> y = Tensor(np.array([1, 1, 4]), mindspore.int32)
    >>> greater_equal = ops.GreaterEqual()
    >>> output = greater_equal(x, y)
    >>> print(output)
    [True True False]

    """
    return P.greater_equal(input, other)


def layer_norm(input, normalized_shape, weight, bias, eps=1e-5):
    r"""
    None
    """
    return P.layer_norm_ext(input, normalized_shape, weight, bias, eps)


def less(input, other):
    r"""
    Computes the boolean value of :math:`input < other` element-wise.

    Inputs of `input` and `other` comply with the implicit type conversion rules to make the data types consistent.
    The inputs must be two tensors or one tensor and one scalar.
    When the inputs are one tensor and one scalar,
    the scalar could only be a constant.

    .. math::

        out_{i} =\begin{cases}
            & \text{True,    if } input_{i}<other_{i} \\
            & \text{False,   if } input_{i}>=other_{i}
            \end{cases}

    Args:
        input (Union[Tensor, Number, bool]): The first input is a number or
            a bool or a tensor whose data type is number or bool.
        other (Union[Tensor, Number, bool]): The second input is a number or
            a bool when the first input is a tensor, or it can be a tensor whose data type is number or bool.

    Returns:
        Tensor, the shape is the same as the one after broadcasting,and the data type is bool.

    Raises:
        TypeError: If `input` and `other` is not one of the following: Tensor, Number, bool.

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
    return P.less(input, other)


def masked_fill(selfRef, mask, value):
    r"""
    Fills elements of Tensor with value where mask is True.
The shapes of `selfRef` and `mask` need to be the same or broadcastable.

Args:
    selfRef (Tensor): The source Tensor whose data type is one of bool, uint8, int8, int16, int32,
                int64, float16, float32, float64, complex64, complex128.
    mask (Tensor[bool]): The boolean mask.
    value (Union[float, Tensor]): The value to fill in with, which dtype is the same as `selfRef`.

Returns:
    selfRef Tensor.

Raises:
    TypeError: If dtype of `mask` is not bool.
    TypeError: If `selfRef` or `mask` is not a Tensor.
    ValueError: If the shapes of `selfRef` and `mask` could not be broadcast.
    TypeError: If dtype of `selfRef` or `value` is not one of bool, uint8, int8, int16, int32,
               int64, float16, float32, float64, complex64, complex128.
    TypeError: If dtype of `value` is different from that of `selfRef`.
    TypeError: If `value` is neither float number nor Tensor.

Supported Platforms:
    ``Ascend`` ``GPU`` ``CPU``

Examples:
    >>> import mindspore
    >>> import numpy as np
    >>> from mindspore import Tensor, ops
    >>> from mindspore.ops.auto_generate.gen_pyboost_func import masked_fill
    >>> selfRef = Tensor(np.array([1., 2., 3., 4.]), mindspore.float32)
    >>> mask = Tensor(np.array([True, True, False, True]), mindspore.bool_)
    >>> output = masked_fill(selfRef, mask, 0.5)
    >>> print(output)
    [0.5 0.5 3.  0.5]

    """
    return P.masked_fill(selfRef, mask, value)


def matmul(input, mat2):
    r"""
    None
    """
    return P.matmul(input, mat2)


def mul(input, mat2):
    r"""
    None
    """
    return P.mul(input, mat2)


def sqrt(input):
    r"""
    None
    """
    return P.sqrt(input)


def sub(input, mat2):
    r"""
    None
    """
    return P.sub_ext(input, mat2)


def transpose(input, perm):
    r"""
    None
    """
    return P.transpose(input, perm)


def reshape(input, shape):
    r"""
    None
    """
    return P.reshape(input, shape)


def add(input, other, alpha=1):
    r"""
    Adds two input tensors element-wise with alpha.

Note:
  - The two inputs must be a Tensor, when the two inputs have different shapes,
    they must be able to broadcast to a common shape.
  - The two inputs comply with the implicit type conversion rules to make the data types
    consistent.
  - When input is Tensor, it's dimension should be greater than or equal to 1.

Inputs:
  - **self** (Tensor) - The first input must be a tensor 
  - **other** (Tensor) - The second input must be a tensor
  - **alpha** (number.Number) -

Outputs:
  Tensor, the shape is the same as the one of the input `self` , `other` after broadcasting,
  and the data type is the one with higher precision or higher digits among the two inputs.

Supported Platforms:
  ``Ascend`` ``GPU`` ``CPU``

Examples:
  >>> import mindspore
  >>> import numpy as np
  >>> from mindspore import Tensor, ops
  >>> # case 1: x and y are both Tensor.
  >>> add = ops.Add()
  >>> x = Tensor(np.array([1, 2, 3]).astype(np.float32))
  >>> y = Tensor(np.array([4, 5, 6]).astype(np.float32))
  >>> output = add(x, y)
  >>> print(output)
  [5. 7. 9.]
  >>> # case 2: x is a scalar and y is a Tensor
  >>> add = ops.Add()
  >>> x = Tensor(1, mindspore.int32)
  >>> y = Tensor(np.array([4, 5, 6]).astype(np.float32))
  >>> output = add(x, y)
  >>> print(output)
  [5. 6. 7.]
  >>> # the data type of x is int32, the data type of y is float32,
  >>> # and the output is the data format of higher precision float32.
  >>> print(output.dtype)
  Float32
  >>> # case 3: one of x and y is a bool scalar
  >>> add = ops.Add()
  >>> x = True
  >>> y = Tensor(np.array([4, 5, 6]).astype(np.float32))
  >>> output = add(x, y)
  >>> print(output)
  [5. 6. 7.]
  >>> # case 4: one of x and y is a bool Tensor
  >>> add = ops.Add()
  >>> x = Tensor(np.array([True, False, True]), mindspore.bool_)
  >>> y = Tensor(np.array([4, 5, 6]).astype(np.float32))
  >>> output = add(x, y)
  >>> print(output)
  [5. 5. 7.]

    """
    return P.add_ext(input, other, alpha)

__all__ = ['baddbmm', 'add']
