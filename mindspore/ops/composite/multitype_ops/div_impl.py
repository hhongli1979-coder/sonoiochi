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

"""Implementation for internal polymorphism `div` operations."""

from . import _constexpr_utils as const_utils
from ... import functional as F
from ...composite import base

div = base.MultitypeFuncGraph("div", True)
"""
div is a metafuncgraph object which will div two objects according to input type
using ".register" decorator
"""


@div.register("Number", "Number")
def _scalar_div_scalar(x, y):
    """
    Two numbers divide.

    Args:
       x (Number): The first number.
       y (Number): The second number.

    Returns:
       Number, equal to x / y
    """
    return const_utils.scalar_div(x, y)


@div.register("Number", "Tensor")
@div.register("Tensor", "Number")
@div.register("Tensor", "Tensor")
def _tensor_div(x, y):
    """
    Two tensors divide by element wise.

    Args:
        x (Tensor, Number): The first input.
        y (Tensor, Number): The second input.

    Returns:
        Tensor, has the same dtype as x.
    """
    return F.tensor_div(x, y)
