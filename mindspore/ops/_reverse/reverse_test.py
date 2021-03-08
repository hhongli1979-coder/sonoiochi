# Copyright 2021 Huawei Technologies Co., Ltd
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

"""temp test for reverse pass"""

from .. import operations as P
from .reverse_base import reverse_getters

neg = P.Neg()


@reverse_getters.register(P.Neg)
def get_reverse_neg(self):
    """Generate reverse for Neg"""

    def reverse(out):
        return neg(out)

    return reverse