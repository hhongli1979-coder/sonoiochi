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

"""Implementation for internal polymorphism `logical and` operations."""

from . import _constexpr_utils as const_utils
from ... import functional as F
from ...composite import base

# logical_and is a metagraph object which will generate function according to input type
# using ".register" decorator
logical_and = base.MultitypeFuncGraph("logical_and", True)


@logical_and.register("Number", "Number")
def _number_logical_and_number(x, y):
    """
    Return logical and operation result of x and y.

    Args:
       x(Number): The first number.
       y(Number): The second number.

    Returns:
       bool, equal to 'x and y'.
   """
    return const_utils.scalar_and(x, y)


@logical_and.register("Tensor", "Number")
@logical_and.register("Number", "Tensor")
@logical_and.register("Tensor", "Tensor")
def _tensor_logical_and(x, y):
    """
    Two tensors logical and by element wise.

    Args:
       x(Tensor, Number): The first input whose dtype is bool.
       y(Tensor, Number): The second input whose dtype is bool.

    Returns:
       Tensor, the dtype is bool.
   """
    return F.logical_and(x, y)
