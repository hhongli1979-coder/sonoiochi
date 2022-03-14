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

"""
Function operator.

A collection of function to build neural networks or to compute functions.
"""

from . import array_func, debug_func, inner_func, math_func, other_func
from .array_func import (unique, eye, fill, fill_, tile, size, ones_like, shape, shape_, dyn_shape, rank,
                         reshape, reshape_, tensor_slice, slice, strided_slice, same_type_shape, sort, tensor_range,
                         scalar_to_array, scalar_to_tensor, tuple_to_array, expand_dims, transpose, squeeze,
                         scatter_nd, gather, gather_d, gather_nd, scatter_update, tensor_scatter_update,
                         scatter_nd_update, stack)
from .inner_func import scalar_cast
from .math_func import (addn, absolute, abs, tensor_add, add, neg_tensor, neg, tensor_lt, less, tensor_le, le,
                        tensor_gt, gt, tensor_ge, ge, tensor_sub, sub, tensor_mul, mul, tensor_div, real_div,
                        tensor_floordiv, floor_div, tensor_pow, pow, tensor_mod, floor_mod, tensor_exp, exp, invert,
                        tensor_expm1, expm1, equal, not_equal, ne, isfinite, isnan, assign_sub, assign_add, square,
                        square_, sqrt, log, reduce_sum, reduce_max, reduce_min, reduce_mean, reduce_prod, maximum,
                        minimum, floor, logical_not, logical_or, logical_and, sin, cos, tan, asin, acos, atan, sinh,
                        cosh, tanh, asinh, acosh, atanh, atan2, bitwise_and, bitwise_or, bitwise_xor, erf, erfc)
from .other_func import (check_bprop, assign, depend, identity)

from ..._c_expression import security
if not security.enable_security():
    from .debug_func import (print, print_)

__all__ = []
__all__.extend(array_func.__all__)
__all__.extend(debug_func.__all__)
__all__.extend(inner_func.__all__)
__all__.extend(math_func.__all__)
__all__.extend(other_func.__all__)
