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

"""Implementation for internal polymorphism `logical or` operations."""

from . import _constexpr_utils as const_utils
from ... import functional as F
from ...composite import base

# logical_or is a metagraph object which will generate function according to input type
# using ".register" decorator
logical_or = base.MultitypeFuncGraph("logical_or", True)


@logical_or.register("Number", "Number")
def _logical_or_scala(x, y):
    """
    Return logical or operation result of x and y.

    Args:
       x(Number): The first number.
       y(Number): The second number.

    Returns:
       bool, equal to 'x or y'.
   """
    return const_utils.scalar_or(x, y)


@logical_or.register("Tensor", "Number")
@logical_or.register("Number", "Tensor")
@logical_or.register("Tensor", "Tensor")
def _logical_or_tensor(x, y):
    """
    Two tensors logical or by element wise.

    Args:
       x(Tensor, Number): The first input whose dtype is bool.
       y(Tensor, Number): The second input whose dtype is bool.

    Returns:
       Tensor, the dtype is bool.
   """
    return F.logical_or(x, y)
