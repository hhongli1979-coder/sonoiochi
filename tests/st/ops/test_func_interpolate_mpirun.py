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

import os
import pytest


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.env_onecard
def test_interpolate_area_5d_mpirun():
    """
    Feature: interpolate
    Description: Verify the result of interpolate area mode
                1. 5D size
                2. 5D scale_factor
    Expectation: success
    """
    count = 0
    while count < 10:
        count += 1
        ret = os.system("mpirun -n 1 pytest -s -v test_func_interpolate.py::test_interpolate_area_5d")
        assert ret == 0
