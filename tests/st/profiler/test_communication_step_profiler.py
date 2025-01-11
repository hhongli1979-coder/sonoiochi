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

from mindspore.profiler.common.path_manager import PathManager

from file_check import FileChecker
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_dynamic_step_kbk_profiler():
    kbk_output_path = "./kbk_communication"
    return_code = os.system(
        "msrun --worker_num=8 --local_worker_num=8 --join=True python -m train_all_reduce_profiler "
        "train_kbk_all_reduce_profiler")
    assert return_code == 0
    ascend_ms_dir_nums = len(
        [d for d in os.listdir(kbk_output_path) if os.path.isdir(os.path.join(kbk_output_path, d))])
    assert ascend_ms_dir_nums == 8
    # 1. Check communication.json file
    communication_json = os.path.join(
        glob.glob(f"{kbk_output_path}/*_ascend_ms")[0],
        "ASCEND_PROFILER_OUTPUT",
        "communication.json"
    )
    # 2. Check communication_matrix.json file
    communication_matrix_json = os.path.join(
        glob.glob(f"{kbk_output_path}/*_ascend_ms")[0],
        "ASCEND_PROFILER_OUTPUT",
        "communication_matrix.json"
    )
    FileChecker.check_json_keys(communication_json, ["step1", "step2", "step3", "step4"])
    FileChecker.check_json_keys(communication_matrix_json, ["step1", "step2", "step3", "step4"])
    PathManager.remove_path_safety(kbk_output_path)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_dynamic_step_pynative_profiler():
    pynative_output_path = "./pynative_communication"
    return_code = os.system(
        "msrun --worker_num=8 --local_worker_num=8 --join=True python train_all_reduce_profiler "
        "train_pynative_all_reduce_profiler")
    assert return_code == 0
    ascend_ms_dir_nums = len([d for d in os.listdir(pynative_output_path)
                              if os.path.isdir(os.path.join(pynative_output_path, d))])
    assert ascend_ms_dir_nums == 8
    # 1. Check communication.json file
    communication_json = os.path.join(
        glob.glob(f"{pynative_output_path}/*_ascend_ms")[0],
        "ASCEND_PROFILER_OUTPUT",
        "communication.json"
    )
    # 2. Check communication_matrix.json file
    communication_matrix_json = os.path.join(
        glob.glob(f"{pynative_output_path}/*_ascend_ms")[0],
        "ASCEND_PROFILER_OUTPUT",
        "communication_matrix.json"
    )
    FileChecker.check_json_keys(communication_json, ["step1", "step2", "step3", "step4"])
    FileChecker.check_json_keys(communication_matrix_json, ["step1", "step2", "step3", "step4"])
    PathManager.remove_path_safety(pynative_output_path)
