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
""" test MSAdapter. """

import pytest
import mindspore as ms
from tests.st.ms_adapter import Tensor
from tests.st.ms_adapter._register.utils import convert_to_ms_tensor, convert_to_adapter_tensor


ms.set_context(mode=ms.PYNATIVE_MODE)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_convert_to_ms_tensor():
    """
    Feature: MSAdapter
    Description: test convert_to_ms_tensor
    Expectation: No exception
    """
    a = Tensor(1)
    b = convert_to_ms_tensor(a)
    return isinstance(b, ms.Tensor)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_convert_to_adapter_tensor():
    """
    Feature: MSAdapter
    Description: test convert_to_adapter_tensor
    Expectation: No exception
    """
    a = ms.Tensor(1)
    b = convert_to_adapter_tensor(a)
    return isinstance(b, Tensor)
    