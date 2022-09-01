# Copyright 2020-2022 Huawei Technologies Co., Ltd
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
import pytest
from mindspore.ops.primitive import constexpr
from mindspore.common.api import ms_function


def _temp_func():
    return 0


@constexpr
def _is_need_compile(func):
    # No matter what the value of mode is, in ms_function scenario, this function always returns true.
    return func is None


@ms_function
def in_ms_function():
    return _is_need_compile(_temp_func)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_cast():
    """
    Feature: test cast operator
    Description: Cast original data type to target data type
    Expectation: success
    """
    assert not _is_need_compile(_temp_func)
    assert in_ms_function()
