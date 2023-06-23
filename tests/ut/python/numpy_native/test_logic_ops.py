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
"""unit tests for numpy logical operations"""

import numpy as onp
import mindspore.numpy as mnp
from mindspore import context

from .utils import rand_int, match_all_arrays, to_tensor

context.set_context(mode=context.PYNATIVE_MODE)


def test_isclose():
    """
    Feature: numpy
    Description: test isclose
    Expectation: pass
    """
    a = [0, 1, 2, float('inf'), float('inf'), float('nan')]
    b = [0, 1, -2, float('-inf'), float('inf'), float('nan')]
    match_all_arrays(mnp.isclose(a, b), onp.isclose(a, b))
    match_all_arrays(mnp.isclose(a, b, equal_nan=True), onp.isclose(a, b, equal_nan=True))

    a = rand_int(2, 3, 4, 5)
    diff = (onp.random.random((2, 3, 4, 5)).astype("float32") - 0.5) / 1000
    b = a + diff
    match_all_arrays(mnp.isclose(to_tensor(a), to_tensor(b), atol=1e-3), onp.isclose(a, b, atol=1e-3))
    match_all_arrays(mnp.isclose(to_tensor(a), to_tensor(b), atol=1e-3, rtol=1e-4),
                     onp.isclose(a, b, atol=1e-3, rtol=1e-4))
    match_all_arrays(mnp.isclose(to_tensor(a), to_tensor(b), atol=1e-2, rtol=1e-6),
                     onp.isclose(a, b, atol=1e-2, rtol=1e-6))

    a = rand_int(2, 3, 4, 5)
    b = rand_int(4, 5)
    match_all_arrays(mnp.isclose(to_tensor(a), to_tensor(b)), onp.isclose(a, b))
