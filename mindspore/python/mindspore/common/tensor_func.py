# Copyright 2020-2022 Huawei Technologies Co., Ltd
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
"""Tensor create functions."""
import numpy as np
import mindspore
from mindspore import Tensor
from mindspore.common.initializer import Normal


def bernoulli_fun(input_p, seed=None, out=None) -> Tensor:
    r"""
    The `input` tensor should be a tensor containing probabilities to be used for drawing the binary random number.
    Hence, all values in `input` have to be in the range: 0 \leq \text{input}_i \leq 10≤input*i*≤1.
    The \text{i}^{th}i*t**h* element of the output tensor will draw a value 11 according to the
    \text{i}^{th}i*t**h* probability value given in `input`.

    Args:
        p (Union[Tensor, float, int]): The shape of p need to be broadcast. Data will be normalized and adjust to
                                       respective weights of the sum.
        seed (int, optional): The seed value for random generating. Default: None.
        out (Tensor, optional): the output tensor. The returned out tensor only has values 0 or 1 and is of the
                                same shape as input and out can have integral dtype.

    Returns:
        out (Tensor), with the same shape and type as x.

    Raises:
        ValueError: If dtype of one of `input_p` is not a number.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore.tensor_fun import bernoulli_fun
        >>> input_x = Tensor(np.array([1, 2, 3]), mindspore.int8)
        >>> output = bernoulli_fun(input_x, seed=1)
        >>> print(output)
        [0 1 0]
        >>> input_p = Tensor(np.array([0.0, 1.0, 1.0]), mindspore.float32)
        >>> output = bernoulli_fun(input_x, seed=-1)
        >>> print(output)
        [0 1 1]
    """
    input_p = np.array(input_p)
    np.random.seed(seed if seed is not None and 0 <= seed <= 2**32 - 1 else None)
    shape_ = input_p.shape
    input_p = input_p.reshape(-1)

    probability = np.array(input_p)
    out = []
    for k in range(len(input_p)):
        r = np.random.rand(1)
        if r <= probability[k]:
            out.append(1)
        else:
            out.append(0)
    out = np.array(out)
    out.reshape(shape_)
    return Tensor(out)


def multinomial(input_tensor, num_samples, replacement=False, out=None, seed=None):
    r"""
    Indices are ordered from left to right according to when each was sampled (first samples
    are placed in first column), input_tensor is the probability weight to be processed.
    If input is a vector, out is a vector of size num_samples. If input is a matrix with m rows,
    out is an matrix of shape (m \times \text{num\_samples})(m×num_samples). If replacement is
    True, samples are drawn with replacement. If not, they are drawn without replacement,
    which means that when a sample index is drawn for a row, it cannot be drawn again for that row.

    Args:
        input_tensor (Union[Tensor, int, float]): the input tensor containing probabilities.
        num_samples (int): number of samples to draw.
        replacement (bool, optional): whether to draw with replacement or not.
        out (Tensor, optional): the output tensor.
        seed (int): set the random seed (0 to 2**32)

    Returns:
        out (Tensor), with the same shape as num_samples and type as input_tensor.

    Raises:
        RuntimeError：If the number of samples taken is greater than the total number of samples.
        TypeError: If dtype of the input_tensor is not int or float.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import multinomial
        >>> input_x = Tensor(np.array([1, 2, 1, 4, 5, 6, 7, 8]), mindspore.int8)
        >>> output = multinomial(input_x, 4, seed = 0)
        >>> print(output)
        [5 7 3 6]
        >>> input_p = Tensor(np.array([0.0, 1.0, 1.0]), mindspore.float32)
        >>> output = multinomial(input_p, 5, replacement = True, seed = 1)
        >>> print(output)
        [1 2 1 1 1]
    """
    def _multinomial(_input_tensor, num_samples, replacement=False):
        out = []
        if replacement:
            boat_list = np.arange(len(_input_tensor))
            probability = np.array(_input_tensor)
            if sum(probability) != 1:
                probability = probability / sum(probability)
            n = len(probability)
            sequence = np.zeros(n + 1)
            sequence[0] = 0

            for i in range(n):
                sequence[i + 1] = sequence[i] + probability[i]  # generate probability interval
            sequence[n] = 1.01  # The last value exceeds 1, so that the following random number r can get 1

            while num_samples - 1 >= 0:
                r = np.random.rand(1)  # generate a [0,1] random variable
                for i in range(n):
                    if sequence[i] <= r < sequence[i + 1]:
                        boat_ = boat_list[i]
                        out.append(boat_ % len(_input_tensor))
                num_samples -= 1
        else:
            if len(_input_tensor) - int((_input_tensor == 0).sum()) < num_samples:
                raise RuntimeError("The number of samples taken shall not be greater than the total number of samples")
            while num_samples - 1 >= 0:
                num_samples -= 1
                boat_list = np.arange(len(_input_tensor))
                # probability distribution
                probability = np.array(_input_tensor)
                if sum(probability) != 1:
                    probability = probability / sum(probability)
                n = len(probability)
                sequence = np.zeros(n + 1)
                sequence[0] = 0

                for i in range(n):
                    sequence[i + 1] = sequence[i] + probability[i]
                sequence[n] = 1.01
                r = np.random.rand(1)
                for i in range(n):
                    if sequence[i] <= r < sequence[i + 1]:
                        boat_ = boat_list[i]
                        out.append(boat_)
                        _input_tensor[i] = 0
        return out

    np.random.seed(seed)

    input_tensor = np.array(input_tensor, dtype=np.float32)
    if input_tensor.ndim > 2:
        raise RuntimeError("prob_dist must be 1 or 2 dim")
    out0 = []

    if input_tensor.ndim == 1:
        output = mindspore.Tensor(_multinomial(input_tensor, num_samples, replacement=replacement))
    elif input_tensor.ndim == 2:
        for item in input_tensor:
            out0.append(_multinomial(item, num_samples, replacement=replacement))
        output = mindspore.Tensor(out0)
    return output


def poisson(input_tensor, seed=None):
    r"""
    Returns a tensor of the same size as `input` with each element sampled from a Poisson
    distribution with rate parameter given by the corresponding element in `input` i.e.,
    \text{out}_i \sim \text{Poisson}(\text{input}_i)out*i*∼Poisson(input*i*)

    Args:
        input_tensor (Union[Tensor, int, float]): the input tensor containing the 
                                                  variable lambda in poisson distribution.
        seed (int, option): set the random seed (0 to 2**32)

    Returns:
        out (Union[Tensor, int]), with the same shape as input_tensor.

    Raises:
        TypeError: If dtype of the input_tensor is not int or float.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import poisson
        >>> input_x = Tensor(np.array([[1, 2, 3], [4, 5, 6]]), mindspore.int8)
        >>> output = poisson(input_x, seed = 0)
        >>> print(output)
            [[2 3 7]
            [1 9 7]]
        >>> input_p = Tensor(np.array([1.0, 2.0, 3.0]), mindspore.float32)
        >>> output = poisson(input_p, seed = 0)
        >>> print(output)
            [2 3 7]
    """
    if isinstance(input_tensor, Tensor):
        input_tensor = Tensor.asnumpy(input_tensor)
    input_tensor = Tensor(input_tensor)
    shape_ = input_tensor.shape
    input_tensor = input_tensor.reshape(-1)
    np.random.seed(seed)
    return Tensor(np.random.poisson(input_tensor).reshape(shape_))


def rand_like(input_tensor, seed=None):
    r"""
    Returns a tensor with the same size as input that is filled with
    random numbers from a uniform distribution on the interval [0, 1)

    Args:
        input_tensor (Union[Tensor, int, float]): the input tensor.
        seed (int, option): set the random seed (0 to 2**32).

    Returns:
        out (Union[Tensor, float]), with the same shape as input_tensor.

    Raises:
        TypeError: If dtype of the input_tensor is not int or float.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import rand_like
        >>> input_x = Tensor(np.array([[1, 2, 3, 9],[1, 2, 3, 9]]), mindspore.int8)
        >>> output = rand_like(input_x, seed = 0)
        >>> print(output)
            [[0.5488135  0.71518937 0.60276338 0.54488318]
             [0.4236548  0.64589411 0.43758721 0.891773  ]]
        >>> input_p = Tensor(np.array([1.0, 2.0, 3.0]), mindspore.float32)
        >>> output = rand_like(input_p, seed = 0)
        >>> print(output)
            [0.5488135  0.71518937 0.60276338]
    """
    input_tensor = np.array(input_tensor)
    shape_ = input_tensor.shape
    input_tensor = input_tensor.reshape(-1)
    x = len(input_tensor)
    np.random.seed(seed)
    return Tensor(np.array([np.random.rand(1) for i in range(x)]).reshape(shape_))


def randint_like(input_tensor, high, low=0, seed=None):
    r"""
    Returns a tensor with the same size as the input tensor,
    and the numerical value is a random number on the interval [low, high],
    if only one int type data is entered, the default value is high,
    if two integers are entered, they are low and high respectively.

    Args:
        input_tensor (Union[Tensor, int, float]): the size of input will determine size of the output tensor.
        low (int, optional) – Lowest integer to be drawn from the distribution. Default: 0.
        high (int) – One above the highest integer to be drawn from the distribution.
        seed (int, optional): set the random seed (0 to 2**32).

    Returns:
        out (Union[Tensor, int]), with the same shape as input_tensor.

    Raises:
        TypeError: If dtype of the input_tensor is not int or float.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import randint_like
        >>> input_x = Tensor(np.array([1., 2., 3., 4., 5.]), mindspore.float32)
        >>> output = randint_like(input_x, 20, seed = 0)
        >>> print(output)
            [12 15  0  3  3]
        >>> output = randint_like(input_x, 20, 100, seed = 0)
        >>> print(output)
            [64 67 84 87 87]
    """
    input_tensor = np.array(input_tensor)
    shape_ = input_tensor.shape
    input_tensor = input_tensor.reshape(-1)
    if low > high:
        high, low = low, high
    x = len(input_tensor)
    np.random.seed(seed)
    return Tensor(np.array([np.random.randint(low, high) for i in range(x)]).reshape(shape_))


def randn_like(input_tensor, seed=None):
    r"""
    Returns a tensor with the same size as input that is filled with random
    numbers from a normal distribution with mean 0 and variance 1.

    Args:
        input_tensor (Union[Tensor, int, float]): the size of input will determine size of the output tensor.
        seed (int, optional): set the random seed (0 to 2**32).

    Returns:
        out (Union[Tensor, int]), with the same shape as input_tensor.

    Raises:
        TypeError: If dtype of the input_tensor is not int or float.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import randn_like
        >>> input_x = Tensor(np.array([1., 2., 3., 4., 5.]), mindspore.float32)
        >>> output = randn_like(input_x, seed = 0)
        >>> print(output)
            [1.7640524 0.4001572 0.978738  2.2408931 1.867558 ]
        >>> input_p = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), mindspore.int32)
        >>> output = randn_like(input_p, seed = 0)
        >>> print(output)
            [[ 1.7640524   0.4001572   0.978738    2.2408931   1.867558  ]
             [-0.9772779   0.95008844 -0.1513572  -0.10321885  0.41059852]]
    """
    input_tensor = np.array(input_tensor)
    shape_ = input_tensor.shape
    input_tensor = input_tensor.reshape(-1)
    x = len(input_tensor)
    np.random.seed(seed)
    return Tensor([np.random.randn() for i in range(x)]).reshape(shape_)


def sparse_coo_tensor(indices=None, values=None, shape=None, coo_tensor=None):
    r"""
    A sparse representation of a set of nonzero elements from a tensor at given indices.
    For a tensor dense, its COOTensor(indices, values, shape) has
    `dense[indices[i]] = values[i]`.

    Args:
        indices (Tensor): A 2-D integer Tensor of shape `[N, ndims]`,
            where N and ndims are the number of `values` and number of dimensions in
            the COOTensor, respectively. Currently, `ndims` must be 2.
            Please make sure that the indices are in range of the given shape.
        values (Tensor): A 1-D tensor of any type and shape `[N]`, which
            supplies the values for each element in `indices`.
        shape (tuple(int)): A integer tuple of size `ndims`,
            which specifies the dense_shape of the sparse tensor.
        coo_tensor (COOTensor): A COOTensor object.

    Returns:
        COOTensor, composed of `indices`, `values`, and `shape`.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> import mindspore.nn as nn
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import sparse_coo_tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=ms.int32)
        >>> values = Tensor([1, 2], dtype=ms.float32)
        >>> shape = (3, 4)
        >>> x = sparse_coo_tensor(indices, values, shape)
        >>> print(x.values)
        [1. 2.]
        >>> print(x.indices)
        [[0 1]
        [1 2]]
        >>> print(x.shape)
        (3, 4)
    """
    return mindspore.COOTensor(indices, values, shape, coo_tensor)


def as_tensor(data, dtype=None):
    r"""
    convert data to tensor in mindspore.

    Args:
        data (array_like): Initial data for the tensor. Can be a list, tuple,
                           NumPy ndarray, scalar, and other types.
        dtype (mindspore.dtype, optional): the desired data type of returned tensor.
                                       Default: if None, infers data type from data.

    Returns:
        Tensor contains the data and the dtype is in mindspore.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> import mindspore.nn as nn
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import as_tensor
        >>> input_data = numpy.array([1, 2, 3])
        >>> ms_tensor = as_tensor(a)
        >>> ms_tensor
        Tensor(shape=[3], dtype=Int64, value= [1, 2, 3])
    """
    return mindspore.Tensor(data, dtype=dtype)


def as_strided(x, shape=None, strides=None, subok=False, writeable=True):
    r"""
    as_strided(input, size, stride, storage_offset=0) -> Tensor
    Create a view of an existing `mindspore.Tensor` :attr:`x` with specified
    :attr:`shape`, :attr:`stride` and :attr:`subok`.

    Args:
        x (Tensor): the input tensor.
        shape (tuple or ints): the shape of the output tensor
        stride (tuple or ints): the stride of the output tensor
        subok (int, optional): the offset in the underlying storage of the output tensor

    Returns:
        Tensor viewed by strides and subok.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import as_stride
        >>> X = numpy.arange(9, dtype=np.int32).reshape(3,3)
        >>> output = as_strided(X, (2, 2), (1, 1))
        >>> print(output)
        [[0 1]
         [1 2]]
    """
    dtype_ = mindspore.Tensor(x).dtype
    x = np.array(x, dtype=np.float64)
    n = x.strides[1]
    strides = tuple(np.array(strides)*n)
    return mindspore.Tensor(np.lib.stride_tricks.as_strided(x, shape, strides, subok, writeable), dtype=dtype_)


def frombuffer(buffer, dtype=mindspore.float64, count=-1, offset=0):
    r"""
    Creates a 1-dimensional :class:`Tensor` from an object that implements
    the Python buffer protocol.
    Skips the first :attr:`offset` bytes in the buffer, and interprets the rest of
    the raw bytes as a 1-dimensional tensor of type :attr:`dtype` with :attr:`count`
    elements.

    Args:
        buffer (object): a Python object that exposes the buffer interface.
        dtype (mindspore.dtype): the desired data type of returned tensor.
        count (int, optional): the number of desired elements to be read. If negative,
                                all the elements (until the end of the buffer) will be read. Default: -1.
        offset (int, optional): the number of bytes to skip at the start of the buffer. Default: 0.

    Returns:
        a 1-dimensional Tensor from an object that implements the Python buffer protocol.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import frombuffer
        >>> from array import array
        >>> input_array = array("d", [1, 2, 3, 4])
        >>> input_array
        array('d', [1.0, 2.0, 3.0, 4.0])
        >>> output = frombuffer(input_array, mindspore.int32)
        >>> print(output)
        [1 2 3 4]
    """
    res = np.frombuffer(buffer=buffer, dtype=np.float64, count=count, offset=offset)
    result = mindspore.Tensor(res, dtype=dtype)
    return result


def empty_strided(size, stride, dtype=mindspore.float64):
    r"""
    Creates a tensor with the specified :attr:`size` and :attr:`stride` and filled with undefined data.

    Args:
        size (tuple of python:ints): the shape of the output tensor.
        stride (tuple of python:ints): the strides of the output tensor.
        dtype (mindspore.dtype, optional): the desired data type of returned tensor.

    Returns:
         a tensor with the specified size and stride and filled with undefined data.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import empty_strided
        >>> size = (3, 3)
        >>> stride = (1, 3)
        >>> output = empty_strided(size, stride)
        >>> print(output)
        [[-0.01712059 -0.00691067  0.01395389]
         [-0.00099344 -0.0125051  -0.0113176 ]
         [ 0.00223543  0.00039709  0.        ]]
    """
    tensor_ = mindspore.Tensor(shape=size, dtype=mindspore.float32, init=Normal())
    item_ls = as_strided(tensor_, shape=size, strides=stride).resize(-1)
    for i in range(size[0]):
        for j in range(size[1]):
            if tensor_[i][j] not in item_ls:
                tensor_[i][j] = 0.0
    return mindspore.Tensor(tensor_, dtype=dtype)


def randpermn(n, out=None):
    r"""
    Returns a random permutation of integers from ``0`` to ``n - 1``.

    Args:
        n (int): the upper bound (exclusive).
        out (Tensor): the output Tensor.

    Returns:
        a random permutation of integers from ``0`` to ``n - 1``.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import Tensor
        >>> from mindspore.tensor_fun import randpermn
        >>> n = 6
        >>> output = randpermn(n)
        >>> print(output)
        [3, 2, 1, 4, 5, 0]
    """
    out = [i for i in range(n)]
    np.random.shuffle(out)
    return Tensor(out)
