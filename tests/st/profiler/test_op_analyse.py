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
"""test cpu profiler"""
import os
import shutil
import sys

import numpy as np
import pytest
from mindspore.profiler import Profiler
from tests.security_utils import security_off_wrap


@pytest.mark.level0
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
@security_off_wrap
def test_cpu_profiling():
    if sys.platform != 'linux':
        return
    operator_info = {
        "Add":
            [
                {"op_side": "gpu",
                 "input_shape": "[2, 2],[2]",
                 "op_occurrences": 2,
                 "op_total_time(us)": 156.864,
                 "op_avg_time(us)": 78.432
                 }
            ]
    }
    data_path = os.path.join(os.getcwd(), 'profiler_data')
    profiler = Profiler(output_path=data_path)
    op_info = profiler.op_analyse(op_name="Add")
    assert op_info == operator_info
