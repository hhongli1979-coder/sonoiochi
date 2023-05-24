# Copyright 2023 Huawei Technologies Co., Ltd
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

"""Implementation for internal polymorphism `abs` operations."""
from __future__ import absolute_import

from mindspore.ops.composite import base
from mindspore.ops import functional as F


abs = base.MultitypeFuncGraph('abs', True)
"""`abs` is a metafuncgraph object which will return the absolute value according to input type using ".register"
decorator. """


@abs.register("Tensor")
def _tensor_add_tensor(x):
    """
    Returns abs(x).

    Args:
        x (Tensor): x

    Returns:
        Tensor, abs(x).
    """
    return F.abs(x)
