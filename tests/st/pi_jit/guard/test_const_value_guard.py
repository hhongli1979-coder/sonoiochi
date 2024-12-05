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
"""Test guard for const value"""
import pytest
import mindspore
from mindspore._c_expression import update_pijit_default_config, get_code_extra
from mindspore.common import Tensor, JitConfig
from mindspore.common.api import jit
from mindspore import context, mutable

from tests.mark_utils import arg_mark
from ..share.utils import match_array

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_guard_for_const_value():
    """
    Feature: Test guard for const value.
    Description: Failing to guard const value three twices will cause to degrade guard level.
    Expectation: Guard failed, should recompile.
    """
    update_pijit_default_config(enable_guard_async_large_value=True)
    @jit(mode="PIJit", jit_config={"enable_dynamic_value":True})
    def func(x, y):
        return x[0] + y
    a = (Tensor([1,2]),1)
    a = mutable(a)
    a.const_arg = True
    b = Tensor([1,2])
    c = func(a, b)
    match_array(c, Tensor([2,4]))
    a = (Tensor([1,4]),1)
    a = mutable(a)
    a.const_arg = True
    c = func(a, b)
    match_array(c, Tensor([2,6]))
    a = (Tensor([2,1]),1)
    a = mutable(a)
    a.const_arg = True
    c = func(a, b)
    match_array(c, Tensor([3,3]))
    a = (Tensor([2,2]),1)
    c = func(a, b)
    match_array(c, Tensor([3,4]))
    update_pijit_default_config(enable_guard_async_large_value=False)
    jcr = get_code_extra(func.__wrapped__)
    assert jcr["compile_count_"] == 3
