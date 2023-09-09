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
import os
import pytest
import subprocess


@pytest.mark.level0
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.env_single
def test_lazy_inline1():
    """
    Feature: lazy_inline.
    Description: Test whether lazy inline can successfullty.
    Expectation: success.
    """
    log_file = "./lazy_inline.log"
    if os.path.exists(log_file):
        os.remove(log_file)
    assert not os.path.exists(log_file)

    cmd = f"export GLOG_v=1; python lazy_inline_src.py  2>&1"
    subprocess.check_output(cmd, shell=True)
    assert os.path.exists(log_file)
    with open(log_file, "r") as f:
        log_data = f.read()
    assert "Enable micro-fold, the folded cell is" in log_data
