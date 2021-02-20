# Copyright 2020-2021 Huawei Technologies Co., Ltd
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

"""Define the reverse rules of math related operations."""

from .. import operations as P
from .reverse_base import reverse_getters

@reverse_getters.register("Neg")
def get_reverse_neg(self):
    """Reverse definition for 'Neg' operation."""
    neg_fun = P.Neg()

    def reverse(out):
        return neg_fun(out)

    return reverse

@reverse_getters.register("Sqrt")
def get_reverse_sqrt(self):
    """Reverse definition for 'Sqrt' operation."""
    square_fun = P.Square()

    def reverse(out):
        return square_fun(out)

    return reverse
