from mindspore.common import CSRTensor, COOTensor
from mindspore.ops.composite.multitype_ops._constexpr_utils import raise_type_error
from mindspore.ops.function import math_func, nn_func


def csr_cos(x: CSRTensor) -> CSRTensor:
    '''
    Returns cos for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_cos(x)
        >>> print(output.values)
        [ 0.5403023  -0.41614684]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_cos')
    return CSRTensor(x.indptr, x.indices, math_func.cos(x.values), x.shape)


def coo_cos(x: COOTensor) -> COOTensor:
    '''
    Returns cos for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_cos(x)
        >>> print(output.values)
        [ 0.5403023  -0.41614684]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_cos')
    return COOTensor(x.indices, math_func.cos(x.values), x.shape)


def csr_tan(x: CSRTensor) -> CSRTensor:
    '''
    Returns tan for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_tan(x)
        >>> print(output.values)
        [-1.5574077 -2.1850398]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_tan')
    return CSRTensor(x.indptr, x.indices, math_func.tan(x.values), x.shape)


def coo_tan(x: COOTensor) -> COOTensor:
    '''
    Returns tan for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_tan(x)
        >>> print(output.values)
        [-1.5574077 -2.1850398]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_tan')
    return COOTensor(x.indices, math_func.tan(x.values), x.shape)


def csr_inv(x: CSRTensor) -> CSRTensor:
    '''
    Returns inv for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_inv(x)
        >>> print(output.values)
        [-1.   0.5]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_inv')
    return CSRTensor(x.indptr, x.indices, math_func.inv(x.values), x.shape)


def coo_inv(x: COOTensor) -> COOTensor:
    '''
    Returns inv for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_inv(x)
        >>> print(output.values)
        [-1.   0.5]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_inv')
    return COOTensor(x.indices, math_func.inv(x.values), x.shape)


def csr_exp(x: CSRTensor) -> CSRTensor:
    '''
    Returns exp for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_exp(x)
        >>> print(output.values)
        [0.36787948 7.3890557 ]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_exp')
    return CSRTensor(x.indptr, x.indices, math_func.exp(x.values), x.shape)


def coo_exp(x: COOTensor) -> COOTensor:
    '''
    Returns exp for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_exp(x)
        >>> print(output.values)
        [0.36787948 7.3890557 ]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_exp')
    return COOTensor(x.indices, math_func.exp(x.values), x.shape)


def csr_relu(x: CSRTensor) -> CSRTensor:
    '''
    Returns relu for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_relu(x)
        >>> print(output.values)
        [0. 2.]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_relu')
    return CSRTensor(x.indptr, x.indices, nn_func.relu(x.values), x.shape)


def coo_relu(x: COOTensor) -> COOTensor:
    '''
    Returns relu for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_relu(x)
        >>> print(output.values)
        [0. 2.]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_relu')
    return COOTensor(x.indices, nn_func.relu(x.values), x.shape)


def csr_expm1(x: CSRTensor) -> CSRTensor:
    '''
    Returns expm1 for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_expm1(x)
        >>> print(output.values)
        [-0.63212055  6.389056  ]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_expm1')
    return CSRTensor(x.indptr, x.indices, math_func.expm1(x.values), x.shape)


def coo_expm1(x: COOTensor) -> COOTensor:
    '''
    Returns expm1 for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_expm1(x)
        >>> print(output.values)
        [-0.63212055  6.389056  ]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_expm1')
    return COOTensor(x.indices, math_func.expm1(x.values), x.shape)


def csr_isfinite(x: CSRTensor) -> CSRTensor:
    '''
    Returns isfinite for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_isfinite(x)
        >>> print(output.values)
        [ True  True]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_isfinite')
    return CSRTensor(x.indptr, x.indices, math_func.isfinite(x.values), x.shape)


def coo_isfinite(x: COOTensor) -> COOTensor:
    '''
    Returns isfinite for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_isfinite(x)
        >>> print(output.values)
        [ True  True]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_isfinite')
    return COOTensor(x.indices, math_func.isfinite(x.values), x.shape)


def csr_asin(x: CSRTensor) -> CSRTensor:
    '''
    Returns asin for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_asin(x)
        >>> print(output.values)
        [-1.5707964        nan]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_asin')
    return CSRTensor(x.indptr, x.indices, math_func.asin(x.values), x.shape)


def coo_asin(x: COOTensor) -> COOTensor:
    '''
    Returns asin for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_asin(x)
        >>> print(output.values)
        [-1.5707964        nan]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_asin')
    return COOTensor(x.indices, math_func.asin(x.values), x.shape)


def csr_sqrt(x: CSRTensor) -> CSRTensor:
    '''
    Returns sqrt for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_sqrt(x)
        >>> print(output.values)
        [      nan 1.4142135]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_sqrt')
    return CSRTensor(x.indptr, x.indices, math_func.sqrt(x.values), x.shape)


def coo_sqrt(x: COOTensor) -> COOTensor:
    '''
    Returns sqrt for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_sqrt(x)
        >>> print(output.values)
        [      nan 1.4142135]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_sqrt')
    return COOTensor(x.indices, math_func.sqrt(x.values), x.shape)


def csr_log(x: CSRTensor) -> CSRTensor:
    '''
    Returns log for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_log(x)
        >>> print(output.values)
        [       nan 0.69314575]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_log')
    return CSRTensor(x.indptr, x.indices, math_func.log(x.values), x.shape)


def coo_log(x: COOTensor) -> COOTensor:
    '''
    Returns log for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_log(x)
        >>> print(output.values)
        [       nan 0.69314575]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_log')
    return COOTensor(x.indices, math_func.log(x.values), x.shape)


def csr_isnan(x: CSRTensor) -> CSRTensor:
    '''
    Returns isnan for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_isnan(x)
        >>> print(output.values)
        [False False]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_isnan')
    return CSRTensor(x.indptr, x.indices, math_func.isnan(x.values), x.shape)


def coo_isnan(x: COOTensor) -> COOTensor:
    '''
    Returns isnan for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_isnan(x)
        >>> print(output.values)
        [False False]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_isnan')
    return COOTensor(x.indices, math_func.isnan(x.values), x.shape)


def csr_acos(x: CSRTensor) -> CSRTensor:
    '''
    Returns acos for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_acos(x)
        >>> print(output.values)
        [3.1415927       nan]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_acos')
    return CSRTensor(x.indptr, x.indices, math_func.acos(x.values), x.shape)


def coo_acos(x: COOTensor) -> COOTensor:
    '''
    Returns acos for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_acos(x)
        >>> print(output.values)
        [3.1415927       nan]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_acos')
    return COOTensor(x.indices, math_func.acos(x.values), x.shape)


def csr_floor(x: CSRTensor) -> CSRTensor:
    '''
    Returns floor for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_floor(x)
        >>> print(output.values)
        [-1.  2.]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_floor')
    return CSRTensor(x.indptr, x.indices, math_func.floor(x.values), x.shape)


def coo_floor(x: COOTensor) -> COOTensor:
    '''
    Returns floor for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_floor(x)
        >>> print(output.values)
        [-1.  2.]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_floor')
    return COOTensor(x.indices, math_func.floor(x.values), x.shape)


def csr_atan(x: CSRTensor) -> CSRTensor:
    '''
    Returns atan for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_atan(x)
        >>> print(output.values)
        [-0.7853982  1.1071488]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_atan')
    return CSRTensor(x.indptr, x.indices, math_func.atan(x.values), x.shape)


def coo_atan(x: COOTensor) -> COOTensor:
    '''
    Returns atan for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_atan(x)
        >>> print(output.values)
        [-0.7853982  1.1071488]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_atan')
    return COOTensor(x.indices, math_func.atan(x.values), x.shape)


def csr_square(x: CSRTensor) -> CSRTensor:
    '''
    Returns square for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_square(x)
        >>> print(output.values)
        [1. 4.]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_square')
    return CSRTensor(x.indptr, x.indices, math_func.square(x.values), x.shape)


def coo_square(x: COOTensor) -> COOTensor:
    '''
    Returns square for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_square(x)
        >>> print(output.values)
        [1. 4.]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_square')
    return COOTensor(x.indices, math_func.square(x.values), x.shape)


def csr_relu6(x: CSRTensor) -> CSRTensor:
    '''
    Returns relu6 for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_relu6(x)
        >>> print(output.values)
        [0. 2.]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_relu6')
    return CSRTensor(x.indptr, x.indices, nn_func.relu6(x.values), x.shape)


def coo_relu6(x: COOTensor) -> COOTensor:
    '''
    Returns relu6 for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_relu6(x)
        >>> print(output.values)
        [0. 2.]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_relu6')
    return COOTensor(x.indices, nn_func.relu6(x.values), x.shape)


def csr_sinh(x: CSRTensor) -> CSRTensor:
    '''
    Returns sinh for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_sinh(x)
        >>> print(output.values)
        [-1.1752012  3.6268604]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_sinh')
    return CSRTensor(x.indptr, x.indices, math_func.sinh(x.values), x.shape)


def coo_sinh(x: COOTensor) -> COOTensor:
    '''
    Returns sinh for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_sinh(x)
        >>> print(output.values)
        [-1.1752012  3.6268604]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_sinh')
    return COOTensor(x.indices, math_func.sinh(x.values), x.shape)


def csr_ceil(x: CSRTensor) -> CSRTensor:
    '''
    Returns ceil for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_ceil(x)
        >>> print(output.values)
        [-1.  2.]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_ceil')
    return CSRTensor(x.indptr, x.indices, math_func.ceil(x.values), x.shape)


def coo_ceil(x: COOTensor) -> COOTensor:
    '''
    Returns ceil for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_ceil(x)
        >>> print(output.values)
        [-1.  2.]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_ceil')
    return COOTensor(x.indices, math_func.ceil(x.values), x.shape)


def csr_cosh(x: CSRTensor) -> CSRTensor:
    '''
    Returns cosh for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_cosh(x)
        >>> print(output.values)
        [1.5430807 3.7621956]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_cosh')
    return CSRTensor(x.indptr, x.indices, math_func.cosh(x.values), x.shape)


def coo_cosh(x: COOTensor) -> COOTensor:
    '''
    Returns cosh for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_cosh(x)
        >>> print(output.values)
        [1.5430807 3.7621956]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_cosh')
    return COOTensor(x.indices, math_func.cosh(x.values), x.shape)


def csr_softsign(x: CSRTensor) -> CSRTensor:
    '''
    Returns softsign for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_softsign(x)
        >>> print(output.values)
        [-0.5        0.6666667]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_softsign')
    return CSRTensor(x.indptr, x.indices, nn_func.softsign(x.values), x.shape)


def coo_softsign(x: COOTensor) -> COOTensor:
    '''
    Returns softsign for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_softsign(x)
        >>> print(output.values)
        [-0.5        0.6666667]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_softsign')
    return COOTensor(x.indices, nn_func.softsign(x.values), x.shape)


def csr_log1p(x: CSRTensor) -> CSRTensor:
    '''
    Returns log1p for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_log1p(x)
        >>> print(output.values)
        [     -inf 1.0986123]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_log1p')
    return CSRTensor(x.indptr, x.indices, math_func.log1p(x.values), x.shape)


def coo_log1p(x: COOTensor) -> COOTensor:
    '''
    Returns log1p for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_log1p(x)
        >>> print(output.values)
        [     -inf 1.0986123]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_log1p')
    return COOTensor(x.indices, math_func.log1p(x.values), x.shape)


def csr_round(x: CSRTensor) -> CSRTensor:
    '''
    Returns round for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_round(x)
        >>> print(output.values)
        [-1.  2.]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_round')
    return CSRTensor(x.indptr, x.indices, math_func.round(x.values), x.shape)


def coo_round(x: COOTensor) -> COOTensor:
    '''
    Returns round for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_round(x)
        >>> print(output.values)
        [-1.  2.]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_round')
    return COOTensor(x.indices, math_func.round(x.values), x.shape)


def csr_tanh(x: CSRTensor) -> CSRTensor:
    '''
    Returns tanh for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_tanh(x)
        >>> print(output.values)
        [-0.7615942  0.9640276]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_tanh')
    return CSRTensor(x.indptr, x.indices, math_func.tanh(x.values), x.shape)


def coo_tanh(x: COOTensor) -> COOTensor:
    '''
    Returns tanh for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_tanh(x)
        >>> print(output.values)
        [-0.7615942  0.9640276]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_tanh')
    return COOTensor(x.indices, math_func.tanh(x.values), x.shape)


def csr_neg(x: CSRTensor) -> CSRTensor:
    '''
    Returns neg for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_neg(x)
        >>> print(output.values)
        [ 1. -2.]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_neg')
    return CSRTensor(x.indptr, x.indices, math_func.neg(x.values), x.shape)


def coo_neg(x: COOTensor) -> COOTensor:
    '''
    Returns neg for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_neg(x)
        >>> print(output.values)
        [ 1. -2.]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_neg')
    return COOTensor(x.indices, math_func.neg(x.values), x.shape)


def csr_asinh(x: CSRTensor) -> CSRTensor:
    '''
    Returns asinh for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_asinh(x)
        >>> print(output.values)
        [-0.8813736  1.4436355]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_asinh')
    return CSRTensor(x.indptr, x.indices, math_func.asinh(x.values), x.shape)


def coo_asinh(x: COOTensor) -> COOTensor:
    '''
    Returns asinh for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_asinh(x)
        >>> print(output.values)
        [-0.8813736  1.4436355]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_asinh')
    return COOTensor(x.indices, math_func.asinh(x.values), x.shape)


def csr_acosh(x: CSRTensor) -> CSRTensor:
    '''
    Returns acosh for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_acosh(x)
        >>> print(output.values)
        [     nan 1.316958]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_acosh')
    return CSRTensor(x.indptr, x.indices, math_func.acosh(x.values), x.shape)


def coo_acosh(x: COOTensor) -> COOTensor:
    '''
    Returns acosh for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_acosh(x)
        >>> print(output.values)
        [     nan 1.316958]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_acosh')
    return COOTensor(x.indices, math_func.acosh(x.values), x.shape)


def csr_abs(x: CSRTensor) -> CSRTensor:
    '''
    Returns abs for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_abs(x)
        >>> print(output.values)
        [1. 2.]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_abs')
    return CSRTensor(x.indptr, x.indices, math_func.abs(x.values), x.shape)


def coo_abs(x: COOTensor) -> COOTensor:
    '''
    Returns abs for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_abs(x)
        >>> print(output.values)
        [1. 2.]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_abs')
    return COOTensor(x.indices, math_func.abs(x.values), x.shape)


def csr_isinf(x: CSRTensor) -> CSRTensor:
    '''
    Returns isinf for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_isinf(x)
        >>> print(output.values)
        [False False]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_isinf')
    return CSRTensor(x.indptr, x.indices, math_func.isinf(x.values), x.shape)


def coo_isinf(x: COOTensor) -> COOTensor:
    '''
    Returns isinf for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_isinf(x)
        >>> print(output.values)
        [False False]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_isinf')
    return COOTensor(x.indices, math_func.isinf(x.values), x.shape)


def csr_atanh(x: CSRTensor) -> CSRTensor:
    '''
    Returns atanh for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_atanh(x)
        >>> print(output.values)
        [-inf  nan]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_atanh')
    return CSRTensor(x.indptr, x.indices, math_func.atanh(x.values), x.shape)


def coo_atanh(x: COOTensor) -> COOTensor:
    '''
    Returns atanh for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_atanh(x)
        >>> print(output.values)
        [-inf  nan]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_atanh')
    return COOTensor(x.indices, math_func.atanh(x.values), x.shape)


def csr_sigmoid(x: CSRTensor) -> CSRTensor:
    '''
    Returns sigmoid for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_sigmoid(x)
        >>> print(output.values)
        [0.26894143 0.8807971 ]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_sigmoid')
    return CSRTensor(x.indptr, x.indices, nn_func.sigmoid(x.values), x.shape)


def coo_sigmoid(x: COOTensor) -> COOTensor:
    '''
    Returns sigmoid for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_sigmoid(x)
        >>> print(output.values)
        [0.26894143 0.8807971 ]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_sigmoid')
    return COOTensor(x.indices, nn_func.sigmoid(x.values), x.shape)


def csr_sin(x: CSRTensor) -> CSRTensor:
    '''
    Returns sin for CSRTensor.

    Args:
        x (CSRTensor): A csr tensor.

    Returns:
        CSRTensor.

    Raises:
        TypeError: If `x` is not a CSRTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)
        >>> indices = Tensor([3, 0], dtype=mstype.int32)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = CSRTensor(indptr, indices, values, shape)
        >>> output = ops.csr_sin(x)
        >>> print(output.values)
        [-0.84147096  0.9092974 ]
    '''
    if not isinstance(x, CSRTensor):
        raise_type_error('Expects CSRTensor for csr_sin')
    return CSRTensor(x.indptr, x.indices, math_func.sin(x.values), x.shape)


def coo_sin(x: COOTensor) -> COOTensor:
    '''
    Returns sin for COOTensor.

    Args:
        x (COOTensor): A coo tensor.

    Returns:
        COOTensor.

    Raises:
        TypeError: If `x` is not a COOTensor.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops, Tensor
        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)
        >>> values = Tensor([-1, 2], dtype=mstype.float32)
        >>> shape = (3, 4)
        >>> x = COOTensor(indices, values, shape)
        >>> output = ops.coo_sin(x)
        >>> print(output.values)
        [-0.84147096  0.9092974 ]
    '''
    if not isinstance(x, COOTensor):
        raise_type_error('Expects COOTensor for coo_sin')
    return COOTensor(x.indices, math_func.sin(x.values), x.shape)


__all__ = ["csr_cos", "csr_tan", "csr_inv", "csr_exp", "csr_relu", "csr_expm1", "csr_isfinite", "csr_asin", "csr_sqrt",
           "csr_log", "csr_isnan", "csr_acos", "csr_floor", "csr_atan", "csr_square", "csr_relu6", "csr_sinh",
           "csr_ceil", "csr_cosh", "csr_softsign", "csr_log1p", "csr_round", "csr_tanh", "csr_neg", "csr_asinh",
           "csr_acosh", "csr_abs", "csr_isinf", "csr_atanh", "csr_sigmoid", "csr_sin", "coo_cos", "coo_tan", "coo_inv",
           "coo_exp", "coo_relu", "coo_expm1", "coo_isfinite", "coo_asin", "coo_sqrt", "coo_log", "coo_isnan",
           "coo_acos", "coo_floor", "coo_atan", "coo_square", "coo_relu6", "coo_sinh", "coo_ceil", "coo_cosh",
           "coo_softsign", "coo_log1p", "coo_round", "coo_tanh", "coo_neg", "coo_asinh", "coo_acosh", "coo_abs",
           "coo_isinf", "coo_atanh", "coo_sigmoid", "coo_sin"]
__all__.sort()
