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

"""Implementation for internal polymorphism `mod` operations."""

from . import _constexpr_utils as const_utils
from ... import functional as F
from ...composite import base

mod = base.MultitypeFuncGraph("mod", True)
"""
`mod` is a metafuncgraph object which will compute the mod of two objects
using ".register" decorator.
"""


@mod.register("Number", "Number")
def _number_mod_number(x, y):
    """
    Two numbers mod.

    Args:
       x(Number): The first number.
       x(Number): The second number.

    Returns:
       bool, equal to 'x % y'.
   """
    return const_utils.scalar_mod(x, y)


@mod.register("Tensor", "Tensor")
@mod.register("Tensor", "Number")
@mod.register("Number", "Tensor")
def _tensor_mod(x, y):
    """
    Two tensors mod by element wise.

    Args:
        x (Tensor, Number): The first input.
        y (Tensor, Number): The second input.

    Returns:
        Tensor, has the same dtype as x.
    """
    return F.tensor_mod(x, y)
