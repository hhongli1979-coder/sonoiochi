# Copyright 2024 Huawei Technologies Co., Ltd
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

"""Operators for tensor inplace."""
from mindspore.ops import signature as sig
from mindspore.ops.primitive import Primitive, prim_arg_register


class AssignAdd(Primitive):
    r"""
    .. code-block::

        prim = ops.AssignAdd()
        out = prim(input, other)

    is equivalent to

    .. code-block::

        input.add_(other)

    Refer to :func:`mindspore.ops.assign_add` for more details.
    """

    __mindspore_signature__ = (
        sig.make_sig('input', dtype=sig.sig_dtype.T),
        sig.make_sig('other', dtype=sig.sig_dtype.T),
    )

    @prim_arg_register
    def __init__(self):
        self.add_prim_attr("inplace_tensor", (1, 0))
        self.add_prim_attr("side_effect_mem", True)
        self.set_inplace_prim(True)


class AssignSub(Primitive):
    r"""
    .. code-block::

        prim = ops.AssignSub()
        out = prim(input, other)

    is equivalent to

    .. code-block::

        input.sub_(other)

    Refer to :func:`mindspore.ops.assign_sub` for more details.
    """

    __mindspore_signature__ = (
        sig.make_sig('input', dtype=sig.sig_dtype.T),
        sig.make_sig('other', dtype=sig.sig_dtype.T),
    )

    @prim_arg_register
    def __init__(self):
        self.add_prim_attr("inplace_tensor", (1, 0))
        self.add_prim_attr("side_effect_mem", True)
        self.set_inplace_prim(True)
