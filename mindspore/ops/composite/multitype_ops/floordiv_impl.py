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

"""Implementation for internal polymorphism `floordiv` operations."""

from . import _constexpr_utils as const_utils
from ... import functional as F
from ...composite import base

floordiv = base.MultitypeFuncGraph("floordiv", True)
"""
`floordiv` is a metafuncgraph object which will compute the floordiv of two objects
using ".register" decorator.
"""


@floordiv.register("Number", "Number")
def _number_floordiv_number(x, y):
    """
    Two numbers floordiv.

    Args:
        x (Number): The first number.
        y (Number): The second number.

    Returns:
        Number, equal to x // y.
    """
    return const_utils.scalar_floordiv(x, y)


@floordiv.register("Tensor", "Number")
@floordiv.register("Number", "Tensor")
@floordiv.register("Tensor", "Tensor")
def _tensor_floordiv(x, y):
    """
    Two tensors floordiv by element wise.

    Args:
        x (Tensor, Number): The first input.
        y (Tensor, Number): The second input.

    Returns:
        Tensor, has the same dtype as x.
    """
    return F.tensor_floordiv(x, y)
