# Copyright 2022-2023 Huawei Technologies Co., Ltd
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
import csv
import os
import pytest
import shutil
import sys

from tests.security_utils import security_off_wrap


def cleanup():
    data_path = os.path.join(os.getcwd(), "data")
    kernel_meta_path = os.path.join(os.getcwd(), "kernel_data")
    cache_path = os.path.join(os.getcwd(), "__pycache__")
    if os.path.exists(data_path):
        shutil.rmtree(data_path)
    if os.path.exists(kernel_meta_path):
        shutil.rmtree(kernel_meta_path)
    if os.path.exists(cache_path):
        shutil.rmtree(cache_path)


class CheckProfilerFiles:
    def __init__(self, profiler_path, device_target):
        """Arges init."""
        self.profiler_path = profiler_path
        self.device_target = device_target
        self.ascend_ms_path = None

        if device_target == "Ascend":
            for i in range(8):
                self.rank_id = i
                self.device_id = i
                self.ascend_ms_path = os.path.join(self.profiler_path, fr'rank-{self.rank_id}', 'ASCEND_OUTPUT_PATH')
                self.ascend_ms_path = glob.glob(self.ascend_ms_path)[0]

                self._check_ascend_ms_profiling_file()

    def _check_ascend_ms_profiling_file(self):
        assert os.path.isdir(self.ascend_ms_path)
        step_trace_time_file = os.path.join(self.ascend_ms_path, 'step_trace_time.csv')
        communication_file = os.path.join(self.ascend_ms_path, 'communication.json')
        communication_matrix_file = os.path.join(self.ascend_ms_path, 'communication_matrix.json')

        ascend_ms_files = (step_trace_time_file, communication_file, communication_matrix_file)
        for file in ascend_ms_files:
            assert os.path.isfile(file)


class TestEnvEnableProfiler:
    profiler_path = os.path.join(os.getcwd(), f'data/profiler/')

    @classmethod
    def setup_class(cls):
        """Run begin all test case start."""
        cleanup()

    @staticmethod
    def teardown():
        """Run after each test case end."""
        cleanup()

    @pytest.mark.level1
    @pytest.mark.platform_arm_ascend_training
    @pytest.mark.platform_x86_ascend_training
    @pytest.mark.env_onecard
    @security_off_wrap
    def test_ascend_ms_profiler_time(self):
        CheckProfilerFiles(self.profiler_path, "Ascend")
        assert status == 0
