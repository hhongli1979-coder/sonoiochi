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
"""test Control flow(if) implement"""
import pytest
import mindspore.context as context
from mindspore import Tensor, jit
from mindspore.common import dtype as mstype

@jit(mode="PIJit")
def single_branch(x, y):
    if x == "is a value":
        return y
    else:
        return x

@jit(mode="PIJit")
def direct_branch(x, y):
    if x:
        return y
    else:
        return x

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [single_branch, direct_branch])
def test_branch(func):
    """
    Feature: Control flow(if) implement
    Description: test single branch and direct branch
    Expectation: success.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = "is a value"
    y = Tensor(10, mstype.float32)
    assert func(x, y) == y
test_branch(single_branch)
test_branch(direct_branch)