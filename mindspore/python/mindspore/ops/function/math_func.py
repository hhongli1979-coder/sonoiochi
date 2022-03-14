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

"""Defines math operators with functional form."""

from mindspore.ops import operations as P


addn_ = P.AddN()
def addn(x):
    """
    Refer to :class:`mindspore.ops.AddN`.

    .. warning::
        This module is in beta.
    """
    return addn_(x)

absolute = P.Abs()
def abs(x):
    """
    Refer to :class:`mindspore.ops.Abs`.

    .. warning::
        This module is in beta.
    """
    return absolute(x)

tensor_add = P.Add()
def add(x, y):
    """
    Refer to :class:`mindspore.ops.Add`.

    .. warning::
        This module is in beta.
    """
    return tensor_add(x, y)

neg_tensor = P.Neg()
def neg(x):
    """
    Refer to :class:`mindspore.ops.Neg`.

    .. warning::
        This module is in beta.
    """
    return neg_tensor(x)

tensor_lt = P.Less()
def less(x, y):
    """
    Refer to :class:`mindspore.ops.Less`.

    .. warning::
        This module is in beta.
    """
    return tensor_lt(x, y)

tensor_le = P.LessEqual()
def le(x, y):
    """
    Refer to :class:`mindspore.ops.LessEqual`.

    .. warning::
        This module is in beta.
    """
    return tensor_le(x, y)

tensor_gt = P.Greater()
def gt(x, y):
    """
    Refer to :class:`mindspore.ops.Greater`.

    .. warning::
        This module is in beta.
    """
    return tensor_gt(x, y)

tensor_ge = P.GreaterEqual()
def ge(x, y):
    """
    Refer to :class:`mindspore.ops.GreaterEqual`.

    .. warning::
        This module is in beta.
    """
    return tensor_ge(x, y)

tensor_sub = P.Sub()
def sub(x, y):
    """
    Refer to :class:`mindspore.ops.Sub`.

    .. warning::
        This module is in beta.
    """
    return tensor_sub(x, y)

tensor_mul = P.Mul()
def mul(x, y):
    """
    Refer to :class:`mindspore.ops.Mul`.

    .. warning::
        This module is in beta.
    """
    return tensor_mul(x, y)

tensor_div = P.RealDiv()
def real_div(x, y):
    """
    Refer to :class:`mindspore.ops.RealDiv`.

    .. warning::
        This module is in beta.
    """
    return tensor_div(x, y)

tensor_floordiv = P.FloorDiv()
def floor_div(x, y):
    """
    Refer to :class:`mindspore.ops.FloorDiv`.

    .. warning::
        This module is in beta.
    """
    return tensor_floordiv(x, y)

tensor_pow = P.Pow()
def pow(x, y):
    """
    Refer to :class:`mindspore.ops.Pow`.

    .. warning::
        This module is in beta.
    """
    return tensor_pow(x, y)

tensor_mod = P.FloorMod()
def floor_mod(x, y):
    """
    Refer to :class:`mindspore.ops.FloorMod`.

    .. warning::
        This module is in beta.
    """
    return tensor_mod(x, y)

tensor_exp = P.Exp()
def exp(x):
    """
    Refer to :class:`mindspore.ops.Exp`.

    .. warning::
        This module is in beta.
    """
    return tensor_exp(x)

tensor_expm1 = P.Expm1()
def expm1(x):
    """
    Refer to :class:`mindspore.ops.Expm1`.

    .. warning::
        This module is in beta.
    """
    return tensor_expm1(x)

equal_ = P.Equal()
def equal(x, y):
    """
    Refer to :class:`mindspore.ops.Equal`.

    .. warning::
        This module is in beta.
    """
    return equal_(x, y)

not_equal = P.NotEqual()
def ne(x, y):
    """
    Refer to :class:`mindspore.ops.NotEqual`.

    .. warning::
        This module is in beta.
    """
    return not_equal(x, y)

isfinite_ = P.IsFinite()
def isfinite(x):
    """
    Refer to :class:`mindspore.ops.IsFinite`.

    .. warning::
        This module is in beta.
    """
    return isfinite_(x)

isnan_ = P.IsNan()
def isnan(x):
    """
    Refer to :class:`mindspore.ops.IsNan`.

    .. warning::
        This module is in beta.
    """
    return isnan_(x)

assign_sub_ = P.AssignSub()
def assign_sub(variable, value):
    """
    Refer to :class:`mindspore.ops.AssignSub`.

    .. warning::
        This module is in beta.
    """
    return assign_sub_(variable, value)

assign_add_ = P.AssignAdd()
def assign_add(variable, value):
    """
    Refer to :class:`mindspore.ops.AssignAdd`.

    .. warning::
        This module is in beta.
    """
    return assign_add_(variable, value)

square_ = P.Square()
def square(x):
    """
    Refer to :class:`mindspore.ops.Square`.

    .. warning::
        This module is in beta.
    """
    return square_(x)

sqrt_ = P.Sqrt()
def sqrt(x):
    """
    Refer to :class:`mindspore.ops.Sqrt`.

    .. warning::
        This module is in beta.
    """
    return sqrt_(x)

log_ = P.Log()
def log(x):
    """
    Refer to :class:`mindspore.ops.Log`.

    .. warning::
        This module is in beta.
    """
    return log_(x)

reduce_sum = P.ReduceSum()
reduce_max = P.ReduceMax()
reduce_min = P.ReduceMin()
reduce_mean = P.ReduceMean()
reduce_prod = P.ReduceProd()

maximum_ = P.Maximum()
def maximum(x, y):
    """
    Refer to :class:`mindspore.ops.Maximum`.

    .. warning::
        This module is in beta.
    """
    return maximum_(x, y)

minimum_ = P.Minimum()
def minimum(x, y):
    """
    Refer to :class:`mindspore.ops.Minimum`.

    .. warning::
        This module is in beta.
    """
    return minimum_(x, y)

floor_ = P.Floor()
def floor(x):
    """
    Refer to :class:`mindspore.ops.Floor`.

    .. warning::
        This module is in beta.
    """
    return floor_(x)

logical_not_ = P.LogicalNot()
def logical_not(x):
    """
    Refer to :class:`mindspore.ops.LogicalNot`.

    .. warning::
        This module is in beta.
    """
    return logical_not_(x)

logical_or_ = P.LogicalOr()
def logical_or(x):
    """
    Refer to :class:`mindspore.ops.LogicalOr`.

    .. warning::
        This module is in beta.
    """
    return logical_or_(x)

logical_and_ = P.LogicalAnd()
def logical_and(x):
    """
    Refer to :class:`mindspore.ops.LogicalAnd`.

    .. warning::
        This module is in beta.
    """
    return logical_and_(x)

sin_ = P.Sin()
def sin(x):
    """
    Refer to :class:`mindspore.ops.Sin`.

    .. warning::
        This module is in beta.
    """
    return sin_(x)

cos_ = P.Cos()
def cos(x):
    """
    Refer to :class:`mindspore.ops.Cos`.

    .. warning::
        This module is in beta.
    """
    return cos_(x)

tan_ = P.Tan()
def tan(x):
    """
    Refer to :class:`mindspore.ops.Tan`.

    .. warning::
        This module is in beta.
    """
    return tan_(x)

asin_ = P.Asin()
def asin(x):
    """
    Refer to :class:`mindspore.ops.Asin`.

    .. warning::
        This module is in beta.
    """
    return asin(x)

acos_ = P.ACos()
def acos(x):
    """
    Refer to :class:`mindspore.ops.ACos`.

    .. warning::
        This module is in beta.
    """
    return acos(x)

atan_ = P.Atan()
def atan(x):
    """
    Refer to :class:`mindspore.ops.Atan`.

    .. warning::
        This module is in beta.
    """
    return atan_(x)

sinh_ = P.Sinh()
def sinh(x):
    """
    Refer to :class:`mindspore.ops.Sinh`.

    .. warning::
        This module is in beta.
    """
    return sinh_(x)

cosh_ = P.Cosh()
def cosh(x):
    """
    Refer to :class:`mindspore.ops.Cosh`.

    .. warning::
        This module is in beta.
    """
    return cosh_(x)

tanh_ = P.Tanh()
def tanh(x):
    """
    Refer to :class:`mindspore.ops.Tanh`.

    .. warning::
        This module is in beta.
    """
    return tanh_(x)

asinh_ = P.Asinh()
def asinh(x):
    """
    Refer to :class:`mindspore.ops.Asinh`.

    .. warning::
        This module is in beta.
    """
    return asinh_(x)

acosh_ = P.Acosh()
def acosh(x):
    """
    Refer to :class:`mindspore.ops.Acosh`.

    .. warning::
        This module is in beta.
    """
    return acosh_(x)

atanh_ = P.Atanh()
def atanh(x):
    """
    Refer to :class:`mindspore.ops.Atanh`.

    .. warning::
        This module is in beta.
    """
    return atanh_(x)

atan2_ = P.Atan2()
def atan2(x, y):
    """
    Refer to :class:`mindspore.ops.Atan2`.

    .. warning::
        This module is in beta.
    """
    return atan2_(x, y)

bitwise_and_ = P.BitwiseAnd()
def bitwise_and(x, y):
    """
    Refer to :class:`mindspore.ops.BitwiseAnd`.

    .. warning::
        This module is in beta.
    """
    return bitwise_and_(x, y)

bitwise_or_ = P.BitwiseOr()
def bitwise_or(x, y):
    """
    Refer to :class:`mindspore.ops.BitwiseOr`.

    .. warning::
        This module is in beta.
    """
    return bitwise_or_(x, y)

bitwise_xor_ = P.BitwiseXor()
def bitwise_xor(x, y):
    """
    Refer to :class:`mindspore.ops.BitwiseXor`.

    .. warning::
        This module is in beta.
    """
    return bitwise_xor_(x, y)

invert_ = P.Invert()
def invert(x):
    """
    Refer to :class:`mindspore.ops.Invert`.

    .. warning::
        This module is in beta.
    """
    return invert_(x)

erf_ = P.Erf()
def erf(x):
    """
    Refer to :class:`mindspore.ops.Erf`.

    .. warning::
        This module is in beta.
    """
    return erf_(x)

erfc_ = P.Erfc()
def erfc(x):
    """
    Refer to :class:`mindspore.ops.Erfc`.

    .. warning::
        This module is in beta.
    """
    return erfc_(x)

__all__ = [
    'addn',
    'absolute',
    'abs',
    'tensor_add',
    'add',
    'neg_tensor',
    'neg',
    'tensor_lt',
    'less',
    'tensor_le',
    'le',
    'tensor_gt',
    'gt',
    'tensor_ge',
    'ge',
    'tensor_sub',
    'sub',
    'tensor_mul',
    'mul',
    'tensor_div',
    'real_div',
    'tensor_floordiv',
    'floor_div',
    'tensor_pow',
    'pow',
    'tensor_mod',
    'floor_mod',
    'tensor_exp',
    'exp',
    'tensor_expm1',
    'expm1',
    'equal',
    'not_equal',
    'ne',
    'isfinite',
    'isnan',
    'assign_sub',
    'assign_add',
    'square',
    'square_',
    'sqrt',
    'log',
    'reduce_sum',
    'reduce_max',
    'reduce_min',
    'reduce_mean',
    'reduce_prod',
    'maximum',
    'minimum',
    'floor',
    'logical_not',
    'logical_or',
    'logical_and',
    'sin',
    'cos',
    'tan',
    'asin',
    'acos',
    'atan',
    'sinh',
    'cosh',
    'tanh',
    'asinh',
    'acosh',
    'atanh',
    'atan2',
    'bitwise_and',
    'bitwise_or',
    'bitwise_xor',
    'invert',
    'erf',
    'erfc'
]
__all__.sort()
