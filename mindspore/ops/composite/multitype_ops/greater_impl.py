# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Ungreater required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Implementation for internal polymorphism `greater` operations."""

from . import _constexpr_utils as const_utils
from ... import functional as F
from ...composite import base

# greater is a metafuncgraph object which will determine if two objects are greater according to input type
# using ".register" decorator
greater = base.MultitypeFuncGraph("greater", True)


@greater.register("Number", "Number")
def _number_greater_number(x, y):
    """
    Determine whether two numbers are greater.

    Args:
       x(Number): The first number.
       y(Number): The second number.

    Returns:
       bool, equal to x > y.
   """
    return const_utils.scalar_greater(x, y)


@greater.register("Tensor", "Number")
@greater.register("Number", "Tensor")
@greater.register("Tensor", "Tensor")
def _tensor_greater(x, y):
    """
    Determine whether two tensor are greater by element wise.

    Args:
       x(Tensor, Number): The first input.
       y(Tensor, Number): The second input.

    Returns:
       Tensor, the dtype is bool.
   """
    return F.tensor_gt(x, y)
