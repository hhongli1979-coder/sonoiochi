# Copyright 2024-2025 Huawei Technologies Co., Ltd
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
"""test communication step profiler"""
import glob
import os
from unittest import TestCase

from mindspore.profiler.common.path_manager import PathManager
from mindspore.profiler.common.command_executor import CommandExecutor

from file_check import FileChecker
from tests.mark_utils import arg_mark

COMMAND_SUCCESS = 0


class TestCommunicationStepProfiler(TestCase):
    """
    Test communication step profiler
    """

    kbk_output_path = "./kbk_communication"
    kbk_start_stop_output_path = "./kbk_start_stop_communication"
    pynative_output_path = "./pynative_communication"
    ms_run_log_path = "./ms_run_log"
    worker_num = 2
    local_worker_num = 2

    def setup_class(self):
        self.delete_file()
        PathManager.make_dir_safety(self.ms_run_log_path)
        cmd = [
            "msrun",
            f"--worker_num={self.worker_num}",
            f"--local_worker_num={self.local_worker_num}",
            f"--log_dir={self.ms_run_log_path}",
            "--join=True",
            "run_all_reduce_net_with_profiler.py"
        ]

        CommandExecutor.execute(cmd)

    def teardown_class(self):
        # Delete profiler Data
        self.delete_file()

    @classmethod
    def delete_file(cls):
        PathManager.remove_path_safety(cls.kbk_output_path)
        PathManager.remove_path_safety(cls.kbk_start_stop_output_path)
        PathManager.remove_path_safety(cls.pynative_output_path)
        PathManager.remove_path_safety(cls.ms_run_log_path)
        PathManager.remove_file_safety("./aclinit.json")
        PathManager.remove_file_safety("./fusion_result.json")

    @arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard',
              essential_mark='unessential')
    def test_dynamic_step_pynative_profiler(self):
        ascend_ms_dir_nums = len([d for d in os.listdir(self.pynative_output_path)
                                  if os.path.isdir(os.path.join(self.pynative_output_path, d))])
        self.assertEqual(ascend_ms_dir_nums, 2, "The number of data generated in pynative mode is incorrect.")
        # 1. Check communication.json file
        communication_json = os.path.join(
            glob.glob(f"{self.pynative_output_path}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "communication.json"
        )
        # 3. Check step_trace_time.csv file
        step_trace_time_csv = os.path.join(
            glob.glob(f"{self.pynative_output_path}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "step_trace_time.csv"
        )
        FileChecker.check_json_keys(communication_json, ["step1", "step2", "step3", "step4"])
        FileChecker.check_csv_items(step_trace_time_csv, {"Step": ["1", "2", "3", "4"]}, fuzzy_match=False)

    @arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard',
              essential_mark='unessential')
    def test_dynamic_step_kbk_profiler(self):
        ascend_ms_dir_nums = len(
            [d for d in os.listdir(self.kbk_output_path) if os.path.isdir(os.path.join(self.kbk_output_path, d))])
        self.assertEqual(ascend_ms_dir_nums, 2, "The number of data generated in kbk mode is incorrect.")
        # 1. Check communication.json file
        communication_json = os.path.join(
            glob.glob(f"{self.kbk_output_path}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "communication.json"
        )
        # 2. Check communication_matrix.json file
        communication_matrix_json = os.path.join(
            glob.glob(f"{self.kbk_output_path}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "communication_matrix.json"
        )
        # 3. Check step_trace_time.csv file
        step_trace_time_csv = os.path.join(
            glob.glob(f"{self.kbk_output_path}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "step_trace_time.csv"
        )
        FileChecker.check_json_keys(communication_json, ["step1", "step2", "step3", "step4"])
        FileChecker.check_json_keys(communication_matrix_json, ["step1", "step2", "step3", "step4"])
        FileChecker.check_csv_items(step_trace_time_csv, {"Step": ["1", "2", "3", "4"]}, fuzzy_match=False)


    @arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard',
              essential_mark='unessential')
    def test_dynamic_start_stop_kbk_profiler(self):
        ascend_ms_dir_nums = len(
            [d for d in os.listdir(self.kbk_start_stop_output_path) if os.path.isdir(os.path.join(
                self.kbk_start_stop_output_path, d))])
        self.assertEqual(ascend_ms_dir_nums, 2, "The number of data generated in start stop kbk mode is incorrect.")
        # 1. Check communication.json file
        communication_json = os.path.join(
            glob.glob(f"{self.kbk_start_stop_output_path}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "communication.json"
        )
        # 2. Check communication_matrix.json file
        communication_matrix_json = os.path.join(
            glob.glob(f"{self.kbk_start_stop_output_path}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "communication_matrix.json"
        )
        # 3. Check step_trace_time.csv file
        step_trace_time_csv = os.path.join(
            glob.glob(f"{self.kbk_start_stop_output_path}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "step_trace_time.csv"
        )
        FileChecker.check_json_keys(communication_json, ["step0"])
        FileChecker.check_json_keys(communication_matrix_json, ["step0"])
        FileChecker.check_csv_items(step_trace_time_csv, {"Step": ["0"]}, fuzzy_match=False)
