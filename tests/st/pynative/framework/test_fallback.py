# Copyright 2025 Huawei Technologies Co., Ltd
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
from mindspore import Tensor
from mindspore._c_expression import NoFallbackGuard
from tests.mark_utils import arg_mark

@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_pynative_fallback():
    """
    Feature: Pynative fallback
    Description: Test pynative fallback
    Expectation: run success
    """
    def __fallback__(cls, func, args={}, kwargs=None):
        if kwargs is None:
            kwargs = {}

        with NoFallbackGuard():
            return func(*args, **kwargs) + 1

    Tensor.__fallback__ = __fallback__

    x = Tensor(1.0)
    y = x.add(x)
    assert y == 3

