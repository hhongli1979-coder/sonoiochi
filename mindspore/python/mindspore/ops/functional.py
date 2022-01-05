# This is the Python adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
#
# Copyright 2021 Huawei Technologies Co., Ltd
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

"""The names of functional part are summarized here."""

from mindspore.common._register_for_tensor import tensor_operator_registry
from mindspore.common import ms_function
from mindspore.common import Tensor
from mindspore._checkparam import Validator as validator
from mindspore._checkparam import Rel
from mindspore.nn.grad.cell_grad import _JvpInner
from mindspore.nn.grad.cell_grad import _VjpInner
from mindspore.ops import _constants
from mindspore.ops.primitive import constexpr
from .primitive import Primitive
from . import operations as P
from .operations import _grad_ops
from .operations import _csr_ops
from .composite import _Grad, Shard
from .._c_expression import security

typeof = Primitive('typeof')
hastype = Primitive('hastype')
cast = P.Cast()
dtype = P.DType()
isconstant = Primitive('is_constant')
isconstant.set_const_prim(True)

issubclass_ = P.IsSubClass()
isinstance_ = P.IsInstance()

eye_ = P.Eye()
def eye(n, m, t):
    """Refer to :class:`mindspore.ops.Eye`."""
    return eye_(n, m, t)

fill_ = P.Fill()
def fill(input_type, input_shape, value):
    """Refer to :class:`mindspore.ops.Fill`."""
    return fill_(input_type, input_shape, value)

tile_ = P.Tile()
def tile(input_x, multiples):
    """Refer to :class:`mindspore.ops.Tile`."""
    return tile_(input_x, multiples)

select_ = P.Select()
def select(input_cond, input_x, input_y):
    """Refer to :class:`mindspore.ops.Select`."""
    return select_(input_cond, input_x, input_y)

size_ = P.Size()
def size(input_x):
    """Refer to :class:`mindspore.ops.Size`."""
    return size_(input_x)

ones_like_ = P.OnesLike()
def ones_like(input_x):
    """Refer to :class:`mindspore.ops.OnesLike`."""
    return ones_like_(input_x)

shape_ = P.Shape()
def shape(input_x):
    """Refer to :class:`mindspore.ops.Shape`."""
    return shape_(input_x)

dyn_shape_ = P.DynamicShape()
def dyn_shape(input_x):
    """Refer to :class:`mindspore.ops.DynamicShape`."""
    return dyn_shape_(input_x)

rank_ = P.Rank()
def rank(input_x):
    """Refer to :class:`mindspore.ops.Rank`."""
    return rank_(input_x)

reshape = P.Reshape()

merge = P.Merge()
geswitch = P.GeSwitch()
addn_ = P.AddN()
def addn(x):
    """Refer to :class:`mindspore.ops.AddN`."""
    return addn_(x)

absolute_ = P.Abs()
def absolute(x):
    """Refer to :class:`mindspore.ops.Abs`."""
    return absolute_(x)

tensor_add = P.Add()
add_ = tensor_add
def add(x, y):
    """Refer to :class:`mindspore.ops.Add`."""
    return add_(x, y)

neg_tensor = P.Neg()
neg_ = neg_tensor
def neg(x):
    """Refer to :class:`mindspore.ops.Neg`."""
    return neg_(x)

tensor_lt = P.Less()
less_ = tensor_lt
def less(x, y):
    """Refer to :class:`mindspore.ops.Less`."""
    return less_(x, y)

tensor_le = P.LessEqual()
le_ = tensor_le
def le(x, y):
    """Refer to :class:`mindspore.ops.LessEqual`."""
    return le_(x, y)

tensor_gt = P.Greater()
gt_ = tensor_gt
def gt(x, y):
    """Refer to :class:`mindspore.ops.Greater`."""
    return gt_(x, y)

tensor_ge = P.GreaterEqual()
ge_ = tensor_ge
def ge(x, y):
    """Refer to :class:`mindspore.ops.GreaterEqual`."""
    return ge_(x, y)

tensor_sub = P.Sub()
sub_ = tensor_sub
def sub(x, y):
    """Refer to :class:`mindspore.ops.Sub`."""
    return sub_(x, y)

tensor_mul = P.Mul()
mul_ = tensor_mul
def mul(x, y):
    """Refer to :class:`mindspore.ops.Mul`."""
    return mul_(x, y)

tensor_div = P.RealDiv()
div_ = tensor_div
def div(x, y):
    """Refer to :class:`mindspore.ops.RealDiv`."""
    return div_(x, y)

tensor_floordiv = P.FloorDiv()
floordiv_ = tensor_floordiv
def floordiv(x, y):
    """Refer to :class:`mindspore.ops.FloorDiv`."""
    return floordiv_(x, y)

tensor_pow = P.Pow()
pows_ = tensor_pow
def pows(x, y):
    """Refer to :class:`mindspore.ops.Pow`."""
    return pows_(x, y)

tensor_mod = P.FloorMod()
floormod_ = tensor_mod
def floormod(x, y):
    """Refer to :class:`mindspore.ops.FloorMod`."""
    return floormod_(x, y)

tensor_exp = P.Exp()
exp_ = tensor_exp
def exp(x):
    """Refer to :class:`mindspore.ops.Exp`."""
    return exp_(x)

tensor_expm1 = P.Expm1()
expm1_ = tensor_expm1
def expm1(x):
    """Refer to :class:`mindspore.ops.Expm1`."""
    return expm1_(x)

tensor_slice_ = P.Slice()
def tensor_slice(input_x, input_begin, input_size):
    """Refer to :class:`mindspore.ops.Slice`."""
    return tensor_slice(input_x, input_begin, input_size)

strided_slice = P.StridedSlice()
same_type_shape_ = P.SameTypeShape()
def same_type_shape(x, y):
    """Refer to :class:`mindspore.ops.SameTypeShape`."""
    return same_type_shape_(x, y)

check_bprop = P.CheckBprop()
equal_ = P.Equal()
def equal(x, y):
    """Refer to :class:`mindspore.ops.Equal`."""
    return equal_(x, y)

not_equal_ = P.NotEqual()
def not_equal(x, y):
    """Refer to :class:`mindspore.ops.NotEqual`."""
    return not_equal_(x, y)

isfinite_ = P.IsFinite()
def isfinite(x):
    """Refer to :class:`mindspore.ops.IsFinite`."""
    return isfinite_(x)

isnan_ = P.IsNan()
def isnan(x):
    """Refer to :class:`mindspore.ops.IsNan`."""
    return isnan_(x)

assign_sub_ = P.AssignSub()
def assign_sub(variable, value):
    """Refer to :class:`mindspore.ops.AssignSub`."""
    return assign_sub_(variable, value)

assign_add_ = P.AssignAdd()
def assign_add(variable, value):
    """Refer to :class:`mindspore.ops.AssignAdd`."""
    return assign_add_(variable, value)

assign_ = P.Assign()
def assign(variable, value):
    """Refer to :class:`mindspore.ops.Assign`."""
    return assign_(variable, value)

square_ = P.Square()
def square(x):
    """Refer to :class:`mindspore.ops.Square`."""
    return square_(x)

sqrt_ = P.Sqrt()
def sqrt(x):
    """Refer to :class:`mindspore.ops.Sqrt`."""
    return sqrt_(x)

log_ = P.Log()
def log(x):
    """Refer to :class:`mindspore.ops.Log`."""
    return log_(x)

reduce_sum = P.ReduceSum()
reduce_max = P.ReduceMax()
reduce_min = P.ReduceMin()
reduce_mean = P.ReduceMean()
reduce_prod = P.ReduceProd()
maximum_ = P.Maximum()
def maximum(x, y):
    """Refer to :class:`mindspore.ops.Maximum`."""
    return maximum_(x, y)

minimum_ = P.Minimum()
def minimum(x, y):
    """Refer to :class:`mindspore.ops.Minimum`."""
    return minimum_(x, y)

floor_ = P.Floor()
def floor(x):
    """Refer to :class:`mindspore.ops.Floor`."""
    return floor_(x)

logical_not_ = P.LogicalNot()
def logical_not(x):
    """Refer to :class:`mindspore.ops.LogicalNot`."""
    return logical_not_(x)

logical_or_ = P.LogicalOr()
def logical_or(x):
    """Refer to :class:`mindspore.ops.LogicalOr`."""
    return logical_or_(x)

logical_and_ = P.LogicalAnd()
def logical_and(x):
    """Refer to :class:`mindspore.ops.LogicalAnd`."""
    return logical_and_(x)

sin_ = P.Sin()
def sin(x):
    """Refer to :class:`mindspore.ops.Sin`."""
    return sin_(x)

cos_ = P.Cos()
def cos(x):
    """Refer to :class:`mindspore.ops.Cos`."""
    return cos_(x)

tan_ = P.Tan()
def tan(x):
    """Refer to :class:`mindspore.ops.Tan`."""
    return tan_(x)

asin_ = P.Asin()
def asin(x):
    """Refer to :class:`mindspore.ops.Asin`."""
    return asin(x)

acos_ = P.ACos()
def acos(x):
    """Refer to :class:`mindspore.ops.ACos`."""
    return acos(x)

atan_ = P.Atan()
def atan(x):
    """Refer to :class:`mindspore.ops.Atan`."""
    return atan_(x)

sinh_ = P.Sinh()
def sinh(x):
    """Refer to :class:`mindspore.ops.Sinh`."""
    return sinh_(x)

cosh_ = P.Cosh()
def cosh(x):
    """Refer to :class:`mindspore.ops.Cosh`."""
    return cosh_(x)

tanh_ = P.Tanh()
def tanh(x):
    """Refer to :class:`mindspore.ops.Tanh`."""
    return tanh_(x)

asinh_ = P.Asinh()
def asinh(x):
    """Refer to :class:`mindspore.ops.Asinh`."""
    return asinh_(x)

acosh_ = P.Acosh()
def acosh(x):
    """Refer to :class:`mindspore.ops.Acosh`."""
    return acosh_(x)

atanh_ = P.Atanh()
def atanh(x):
    """Refer to :class:`mindspore.ops.Atanh`."""
    return atanh_(x)

atan2_ = P.Atan2()
def atan2(x, y):
    """Refer to :class:`mindspore.ops.Atan2`."""
    return atan2_(x, y)

bitwise_and_ = P.BitwiseAnd()
def bitwise_and(x, y):
    """Refer to :class:`mindspore.ops.BitwiseAnd`."""
    return bitwise_and_(x, y)

bitwise_or_ = P.BitwiseOr()
def bitwise_or(x, y):
    """Refer to :class:`mindspore.ops.BitwiseOr`."""
    return bitwise_or_(x, y)

bitwise_xor_ = P.BitwiseXor()
def bitwise_xor(x, y):
    """Refer to :class:`mindspore.ops.BitwiseXor`."""
    return bitwise_xor_(x, y)

invert_ = P.Invert()
def invert(x):
    """Refer to :class:`mindspore.ops.Invert`."""
    return invert_(x)

erf_ = P.Erf()
def erf(x):
    """Refer to :class:`mindspore.ops.Erf`."""
    return erf_(x)

erfc_ = P.Erfc()
def erfc(x):
    """Refer to :class:`mindspore.ops.Erfc`."""
    return erfc_(x)

sort = P.Sort()
tensor_range = P.Range()

scalar_to_array = P.ScalarToArray()
scalar_to_tensor = P.ScalarToTensor()
tuple_to_array = P.TupleToArray()
scalar_cast = P.ScalarCast()
if not security.enable_security():
    print_ = P.Print()
expand_dims = P.ExpandDims()
transpose = P.Transpose()
squeeze = P.Squeeze()
scatter_nd = P.ScatterNd()
gather = P.Gather()
gather_d = P.GatherD()
gather_nd = P.GatherNd()
scatter_update = P.ScatterUpdate()
tensor_scatter_update = P.TensorScatterUpdate()
scatter_nd_update = P.ScatterNdUpdate()
stack = P.Stack()

csr_mul = _csr_ops.CSRMul()
csr_mv = _csr_ops.CSRMV()
csr_reduce_sum = _csr_ops.CSRReduceSum()


def pack(x):
    """Call stack in this pack function."""
    print("WARNING: 'pack' is deprecated from version 1.1 and will be removed in a future version, use 'stack' instead"
          ".")
    return stack(x)


partial = P.Partial()
# depend: mount a node to another node
depend = P.Depend()
identity = P.identity()

@constexpr
def _convert_grad_position_type(grad_position):
    """Check and convert the type and size of grad position index."""
    if isinstance(grad_position, tuple):
        for gp in grad_position:
            if not isinstance(gp, int):
                raise TypeError(f"For 'F.grad', the element in 'grad_position' should be int, "
                                f"but got {type(gp).__name__}")
            if gp < 0:
                raise ValueError("The element in grad_position must be >= 0.")
    elif isinstance(grad_position, int):
        if grad_position < 0:
            raise ValueError("grad_position must be >= 0.")
        grad_position = (grad_position,)
    else:
        raise TypeError(f"For 'F.grad', the 'grad_position' should be int or tuple, "
                        f"but got {type(grad_position).__name__}")
    return grad_position


grad_by_position = _Grad(get_by_list=False, sens_param=False, get_by_position=True)
grad_by_position_with_sens = _Grad(get_by_list=False, sens_param=True, get_by_position=True)

def grad(fn, grad_position=0, sens_param=False):
    r"""
    A wrapper function to generate the gradient function for the input function.

    Args:
        fn (Union(Cell, function)): Function to do GradOperation.
        grad_position (Union(int, tuple[int])): If int, get the gradient with respect to single input.
            If tuple, get the gradients with respect to selected inputs. 'grad_position' begins with 0. Default: 0.
        sens_param (bool): Whether to append sensitivity (gradient with respect to output) as input.
            If sens_param is False, a 'ones_like(outputs)' sensitivity will be attached automatically. Default: False.

    Returns:
        Function, returns the gradient function for the input function or cell.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> import mindspore.nn as nn
        >>> import mindspore.context as context
        >>> from mindspore import Tensor
        >>> from mindspore.ops.functional import grad
        >>> context.set_context(mode=context.GRAPH_MODE)
        >>> class Net(nn.Cell):
        ...     def construct(self, x, y, z):
        ...         return x*y*z
        >>> x = Tensor(np.array([[1, 2], [3, 4]]).astype(np.float32))
        >>> y = Tensor(np.array([[-2, 3], [-1, 2]]).astype(np.float32))
        >>> z = Tensor(np.array([[0, 3], [5, -1]]).astype(np.float32))
        >>> net = Net()
        >>> output = grad(net, grad_position=(1, 2))(x, y, z)
        >>> print(output)
        (Tensor(shape=[2, 2], dtype=Float32, value=
        [[ 0.00000000e+00,  6.00000000e+00],
         [ 1.50000000e+01, -4.00000000e+00]]), Tensor(shape=[2, 2], dtype=Float32, value=
        [[-2.00000000e+00,  6.00000000e+00],
         [-3.00000000e+00,  8.00000000e+00]]))
    """
    grad_position = _convert_grad_position_type(grad_position)
    if sens_param:
        return grad_by_position_with_sens(fn, None, grad_position)
    return grad_by_position(fn, None, grad_position)


def jvp(fn, inputs, v):
    """
    Compute the jacobian-vector-product of the given network.

    Args:
        fn (Function or Cell): The function or net that takes Tensor inputs and returns a tensor or tuple of Tensors.
        inputs (Tensor or tuple or list): The inputs to `fn`.
        v (Tensor or tuple or list): The shape and type of v should be the same as inputs.

    Returns:
        Tuple, tuple of output and jvp.

        - **netout** (Tensors or Tuple of Tensors) - The output of "fn(inputs)".
        - **jvp** (Tensors or Tuple of Tensors) - The result of the dot product.

    Raises:
        TypeError: If the input is not a tensor or tuple or list of tensors.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore.ops import functional as F
        >>> from mindspore import Tensor
        >>> class Net(nn.Cell):
        ...     def construct(self, x, y):
        ...         return x**3 + y
        >>> x = Tensor(np.array([[1, 2], [3, 4]]).astype(np.float32))
        >>> y = Tensor(np.array([[1, 2], [3, 4]]).astype(np.float32))
        >>> v = Tensor(np.array([[1, 1], [1, 1]]).astype(np.float32))
        >>> output = F.jvp(Net(), (x, y), (v, v))
        >>> print(output[0])
        [[ 2. 10.]
         [30. 68.]]
        >>> print(output[1])
        [[ 4. 13.]
         [28. 49.]]
    """
    jvp_inner = _JvpInner()

    @ms_function
    def _wrap_container(*arg):
        args = arg[1:]
        vectors = arg[0]
        return jvp_inner(fn, vectors, *args)
    if not isinstance(inputs, (Tensor, tuple, list)):
        _raise_type_error()
    if isinstance(inputs, (tuple, list)):
        return _wrap_container(v, *inputs)
    return _wrap_container(v, inputs)


def vjp(fn, inputs, v):
    """
    Compute the vector-jacobian-product of the given network.

    Args:
        fn (Function or Cell): The function or net that takes Tensor inputs and returns a tensor or tuple of Tensors.
        inputs (Tensor or tuple or list): The inputs to `fn`.
        v (Tensor or tuple or list): The shape and type of v should be the same as outputs.

    Returns:
        Tuple, tuple of output and vjp.

        - **netout** (Tensors or Tuple of Tensors) - The output of "fn(inputs)".
        - **vjp** (Tensors or Tuple of Tensors) - The result of the dot product.

    Raises:
        TypeError: If the input is not a tensor or tuple or list of tensors.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore.ops import functional as F
        >>> from mindspore import Tensor
        >>> class Net(nn.Cell):
        ...     def construct(self, x, y):
        ...         return x**3 + y
        >>> x = Tensor(np.array([[1, 2], [3, 4]]).astype(np.float32))
        >>> y = Tensor(np.array([[1, 2], [3, 4]]).astype(np.float32))
        >>> v = Tensor(np.array([[1, 1], [1, 1]]).astype(np.float32))
        >>> output = F.vjp(Net(), (x, y), v)
        >>> print(output[0])
        [[ 2. 10.]
         [30. 68.]]
        >>> print(output[1])
        (Tensor(shape=[2, 2], dtype=Float32, value=
        [[ 3.00000000e+00,  1.20000000e+01],
         [ 2.70000000e+01,  4.80000000e+01]]), Tensor(shape=[2, 2], dtype=Float32, value=
        [[ 1.00000000e+00,  1.00000000e+00],
         [ 1.00000000e+00,  1.00000000e+00]]))
    """
    vjp_inner = _VjpInner()

    @ms_function
    def wrap_container(*arg):
        args = arg[:-1]
        vectors = arg[-1]
        return vjp_inner(fn, *args, vectors)
    if not isinstance(inputs, (Tensor, tuple, list)):
        _raise_type_error()
    if isinstance(inputs, (tuple, list)):
        return wrap_container(*inputs, v)
    return wrap_container(inputs, v)

shard_fn = Shard()
def shard(fn, in_axes, out_axes, device, level=0):
    return shard_fn(fn, in_axes, out_axes, device, level)

def narrow(inputs, axis, start, length):
    """
    Returns a narrowed tensor from input tensor.
    The dimension axis is input from start to start + length.

    Args:
        inputs (Tensor): the tensor to narrow.
        axis (int): the axis along which to narrow.
        start (int): the starting dimension.
        length (int): the distance to the ending dimension.

    Returns:
        Tensor.

        - output (Tensors) - The narrowed tensor.

    Raises:
        TypeError: If the input is not a tensor or tuple or list of tensors.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> from mindspore.ops import functional as F
        >>> from mindspore import Tensor
        >>> x = Tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], mindspore.int32)
        >>> output = F.narrow(x, 0, 0, 2)
        >>> print(output)
        [[ 1 2 3],
         [ 4 5 6]]
        >>> output = F.narrow(x, 1, 1, 2)
        >>> print(output)
        [[ 2 3],
         [ 5 6],
         [ 8 9]]
    """
    validator.check_axis_in_range(axis, inputs.ndim)
    validator.check_int_range(start, 0, inputs.shape[axis], Rel.INC_LEFT)
    validator.check_int_range(length, 1, inputs.shape[axis] - start, Rel.INC_BOTH)

    begins = [0] * inputs.ndim
    begins[axis] = start
    sizes = [i for i in inputs.shape]
    sizes[axis] = length
    return P.Slice()(inputs, begins, sizes)


@constexpr
def _raise_type_error():
    raise TypeError("The inputs type should be a Tensor, tuple or list of Tensor.")


tuple_setitem = Primitive('tuple_setitem')
tuple_getitem = Primitive(_constants.kTupleGetItem)
list_getitem = Primitive('list_getitem')
list_setitem = Primitive('list_setitem')
dict_getitem = Primitive('dict_getitem')
dict_setitem = Primitive('dict_setitem')
tuple_div = Primitive("tuple_div")
tuple_len = Primitive("tuple_len")
list_len = Primitive("list_len")
tuple_reversed = Primitive("tuple_reversed")
make_range = Primitive("make_range")
make_tuple = Primitive('MakeTuple')
make_dict = Primitive('make_dict')
make_list = Primitive('make_list')
make_slice = Primitive('make_slice')
tuple_equal = Primitive("tuple_equal")
list_equal = Primitive("list_equal")
make_ref = Primitive("make_ref")

scalar_add = Primitive(_constants.kScalarAdd)
scalar_mul = Primitive(_constants.kScalarMul)
scalar_sub = Primitive(_constants.kScalarSub)
scalar_div = Primitive(_constants.kScalarDiv)
scalar_floordiv = Primitive(_constants.kScalarFloordiv)
scalar_log = Primitive('scalar_log')
scalar_pow = Primitive(_constants.kScalarPow)
scalar_gt = Primitive('scalar_gt')
scalar_ge = Primitive('scalar_ge')
scalar_le = Primitive('scalar_le')
scalar_lt = Primitive('scalar_lt')
scalar_eq = Primitive('scalar_eq')
scalar_ne = Primitive('scalar_ne')
scalar_uadd = Primitive(_constants.kScalarUadd)
scalar_usub = Primitive(_constants.kScalarUsub)
scalar_mod = Primitive(_constants.kScalarMod)
string_eq = Primitive('string_equal')
string_concat = Primitive('string_concat')
bool_not = Primitive("bool_not")
bool_or = Primitive("bool_or")
bool_and = Primitive("bool_and")
bool_eq = Primitive("bool_eq")
logical_and = P.LogicalAnd()
logical_or = P.LogicalOr()
logical_not = P.LogicalNot()
cumsum = P.CumSum()
cumprod = P.CumProd()
tensor_scatter_add = P.TensorScatterAdd()
array_to_scalar = Primitive('array_to_scalar')
is_ = Primitive("is_")
is_not = Primitive("is_not")
in_dict = Primitive("in_dict")
not_in_dict = Primitive("not_in_dict")
mixed_precision_cast = Primitive("mixed_precision_cast")
broadcast_gradient_args = Primitive('BroadcastGradientArgs')
array_reduce = Primitive('array_reduce')
zeros_like = P.ZerosLike()
distribute = Primitive('distribute')
embed = Primitive('embed')
ref_to_embed = _grad_ops.RefToEmbed()
environ_create = Primitive('EnvironCreate')
environ_set = Primitive('EnvironSet')
environ_get = Primitive('EnrironGet')
environ_add = Primitive('EnvironAdd')
J = Primitive('J')
SliceGetItem = Primitive("SliceGetItem")
switch = Primitive('Switch')
switch_layer = Primitive('switch_layer')
# for sum bprop
reduced_shape = Primitive("reduced_shape")
# shape_mul:input must be shape multiply elements in tuple(shape)
shape_mul = Primitive("shape_mul")
# a primitive to compare between tuple.
stop_gradient = Primitive("stop_gradient")

make_row_tensor = Primitive('MakeRowTensor')
row_tensor_get_values = Primitive('RowTensorGetValues')
row_tensor_get_indices = Primitive('RowTensorGetIndices')
row_tensor_get_dense_shape = Primitive('RowTensorGetDenseShape')
row_tensor_add = Primitive('RowTensorAdd')

make_sparse_tensor = Primitive('MakeSparseTensor')
sparse_tensor_get_values = Primitive('SparseTensorGetValues')
sparse_tensor_get_indices = Primitive('SparseTensorGetIndices')
sparse_tensor_get_dense_shape = Primitive('SparseTensorGetDenseShape')

make_csr_tensor = Primitive('MakeCSRTensor')
csr_tensor_get_values = Primitive('CSRTensorGetValues')
csr_tensor_get_indices = Primitive('CSRTensorGetIndices')
csr_tensor_get_indptr = Primitive('CSRTensorGetIndptr')
csr_tensor_get_shape = Primitive('CSRTensorGetDenseShape')

tensor_operator_registry.register('all', P.ReduceAll)
tensor_operator_registry.register('any', P.ReduceAny)
tensor_operator_registry.register('abs', P.Abs)
tensor_operator_registry.register('mean', P.ReduceMean)
tensor_operator_registry.register('reshape', P.Reshape)
tensor_operator_registry.register('transpose', P.Transpose)
tensor_operator_registry.register('broadcast_to', P.BroadcastTo)
tensor_operator_registry.register('matmul', P.MatMul)
tensor_operator_registry.register('argmax', P.Argmax)
tensor_operator_registry.register('cumsum', P.CumSum)
tensor_operator_registry.register('reduce_max', P.ReduceMax)
tensor_operator_registry.register('reduce_min', P.ReduceMin)
tensor_operator_registry.register('maximum', P.Maximum)
tensor_operator_registry.register('minimum', P.Minimum)
tensor_operator_registry.register('fill', P.Fill)
tensor_operator_registry.register('tile', P.Tile)
tensor_operator_registry.register('logical_not', P.LogicalNot)
tensor_operator_registry.register('sum', P.ReduceSum)
tensor_operator_registry.register('split', P.Split)
# ms cannot support Tensor(True) compare
tensor_operator_registry.register('__eq__', equal)
tensor_operator_registry.register('__ne__', not_equal)
tensor_operator_registry.register('__neg__', neg_tensor)
tensor_operator_registry.register('__lt__', tensor_lt)
tensor_operator_registry.register('__le__', tensor_le)
tensor_operator_registry.register('__gt__', tensor_gt)
tensor_operator_registry.register('__ge__', tensor_ge)
tensor_operator_registry.register('__logical_not__', logical_not)
tensor_operator_registry.register('shape', shape)
tensor_operator_registry.register('squeeze', squeeze)
# support GE backend for no compare operators
tensor_operator_registry.register('cast', cast)
tensor_operator_registry.register('shape_mul', shape_mul)
tensor_operator_registry.register('fill', fill)
tensor_operator_registry.register('concatenate', P.Concat)
tensor_operator_registry.register('eye', eye)
tensor_operator_registry.register('reduce_sum', reduce_sum)
tensor_operator_registry.register('tensor_slice', tensor_slice)
tensor_operator_registry.register('select', select)
tensor_operator_registry.register('gather_d', gather_d)
tensor_operator_registry.register('gather_nd', gather_nd)
tensor_operator_registry.register('stack', P.Stack)
tensor_operator_registry.register('log', log)
tensor_operator_registry.register('floor', floor)
# support sparse tensor operators
tensor_operator_registry.register('csr_mul', csr_mul)
tensor_operator_registry.register('narrow', narrow)
__all__ = [name for name in dir() if name[0] != "_"]
__all__.remove('Primitive')
