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

"""Implementation for internal polymorphism `add` operations."""

from . import _constexpr_utils as const_utils
from ... import functional as F
from ...composite import base

add = base.MultitypeFuncGraph('add', True)
"""`add` is a metafuncgraph object which will add two objects according to input type using ".register" decorator."""

_add_backward = base.MultitypeFuncGraph('add_backward')
"""
`_add_backward` is an metafuncgraph object which will add_backward two objects according to input type
using ".register" decorator.
"""


class _TupleAdd(base.TupleAdd_):
    """
    Adding two tuples.

    Args:
        x (tuple): x
        y (tuple): y

    Returns:
        Tuple, consists of elements of x and elements of y.
    """

    def __init__(self, name):
        base.TupleAdd_.__init__(self, name)

    def __call__(self, *args):
        pass


_tuple_add = _TupleAdd('tuple_add')
"""`_tuple_add` is an metafuncgraph object which will concatenate two tuples to form a tuple."""


@add.register("Number", "Number")
@add.register("String", "String")
@_add_backward.register("Number", "Number")
def _scalar_add_scalar(x, y):
    """
    Two numbers add.

    Args:
        x (Number, String): x
        y (Number, String): y

    Returns:
        Number, equal to x + y.
    """
    return const_utils.scalar_add(x, y)


@add.register("Number", "Tensor")
@add.register("Tensor", "Number")
@add.register("Tensor", "Tensor")
@_add_backward.register("Tensor", "Tensor")
def _tensor_add(x, y):
    """
    Two tensors add by element wise.

    Args:
        x (Tensor, Number): x
        y (Tensor, Number): The dtype is same as x.

    Returns:
        Tensor, has the same dtype as x.
    """
    return F.tensor_add(x, y)


@_add_backward.register("EnvType", "EnvType")
def _add_env(x, y):
    """
    Adds two EnvType variables.

    Args:
        x (EnvType): x
        y (EnvType): y

    Returns:
        EnvType, equal to x + y.
    """
    return F.env_add(x, y)


@add.register("Tuple", "Tuple")
def _add_tuple(x, y):
    """
    Adds two tuples.

    Args:
        x (Tuple): The first tuple.
        y (Tuple): The second tuple.

    Returns:
        Tuple, consists of elements of x and elements of y.
    """
    return _tuple_add(x, y)


hyper_add = base.HyperMap(_add_backward)
