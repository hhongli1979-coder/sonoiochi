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

"""Defines inner operators with functional form."""

from mindspore.ops import operations as P

scalar_cast_ = P.ScalarCast()
def scalar_cast(input_x, input_y):
    """
    Refer to :class:`mindspore.ops.ScalarCast`.

    .. warning::
        This module is in beta.
    """
    return scalar_cast_(input_x, input_y)

__all__ = ['scalar_cast']
