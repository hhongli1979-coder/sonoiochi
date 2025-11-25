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
"""Test profile base function."""

import mindspore


def test_profile_start_step_stop():
    """
    Feature: Profile step stop
    Description: try function twice
    Expectation: run successfully
    """
    prof = mindspore.profiler.profile()
    # before start run
    prof.step()
    # before start stop
    prof.stop()

    # start twice
    prof.start()
    prof.start()


def test_profile_enter_exit():
    """
    Feature: Profile enter exit
    Description: try function
    Expectation: run successfully
    """
    with mindspore.profiler.profile() as prof:
        prof.step()
        prof.stop()
