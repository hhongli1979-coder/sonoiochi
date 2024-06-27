# Copyright 2024 Huawei Technologies Co., Ltd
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
"""
Test module for testing the paralleled llama interface used for mindformers.
How to run this:
pytest tests/st/test_model/test_llama_model/test_parallel_predict.py
"""
import os
import pytest
from tests.st.networks.utils import get_num_from_log

TOELERANCE = 5e-2
PEAK_MEMORY_NAME = "Actual peak memory usage (with fragments):"

os.environ["GLOG_v"] = "1"
os.environ['ASCEND_HOME_PATH'] = "/usr/local/Ascend/latest"
os.environ["MS_ENABLE_LCCL"] = "1"
os.environ["MS_INTERNAL_ENABLE_CUSTOM_KERNEL_LIST"] = "MatMulAllReduce"
os.environ["CUSTOM_MATMUL_SHUFFLE"] = "on"
os.environ["RUN_MODE"] = "predict"


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_single
def test_parallel_predict():
    """
    Feature: Trainer.predict()
    Description: Test trainer for predict.
    Expectation: AssertionError
    """
    test_case = "test_predict"
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    ret = os.system(f"bash {sh_path}/mpirun_launch_llama.sh 4 {test_case}")
    log_path = f"{sh_path}/{test_case}.log"
    os.system(f"grep -E 'ERROR|error' {log_path} -C 10")
    assert ret == 0

    expect_peak_memory = 1897
    peak_memory = get_num_from_log(f"{log_path}", PEAK_MEMORY_NAME)
    assert peak_memory <= expect_peak_memory * (1 + TOELERANCE)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_single
def test_parallel_predict_bf16():
    """
    Feature: Trainer.predict()
    Description: Test trainer for bfloat16 predict.
    Expectation: AssertionError
    """
    test_case = "test_predict_bf16"
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    ret = os.system(
        f"bash {sh_path}/mpirun_launch_llama.sh 4 {test_case}")
    log_path = f"{sh_path}/{test_case}.log"
    os.system(f"grep -E 'ERROR|error' {log_path} -C 10")
    assert ret == 0

    expect_peak_memory = 1897
    peak_memory = get_num_from_log(f"{log_path}", PEAK_MEMORY_NAME)
    assert peak_memory <= expect_peak_memory * (1 + TOELERANCE)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_single
def test_parallel_predict_w8a16():
    """
    Feature: Trainer.predict()
    Description: Test trainer for predict.
    Expectation: AssertionError
    """
    test_case = "test_predict_w8a16"
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    ret = os.system(f"bash {sh_path}/mpirun_launch_llama.sh 4 {test_case}")
    log_path = f"{sh_path}/{test_case}.log"
    os.system(f"grep -E 'ERROR|error' {log_path} -C 10")
    assert ret == 0

    expect_peak_memory = 1794
    peak_memory = get_num_from_log(f"{log_path}", PEAK_MEMORY_NAME)
    assert peak_memory <= expect_peak_memory * (1 + TOELERANCE)


@pytest.mark.level1
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_single
def test_parallel_predict_performance():
    """
    Feature: Trainer.predict()
    Description: Test trainer for predict.
    Expectation: AssertionError
    """
    test_case = "test_predict"
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    ret = os.system(f"bash {sh_path}/mpirun_launch_llama.sh 4 {test_case}")
    log_path = f"{sh_path}/{test_case}.log"
    os.system(f"grep -E 'ERROR|error' {log_path} -C 10")
    assert ret == 0

    expect_peak_memory = 1897
    peak_memory = get_num_from_log(f"{log_path}", PEAK_MEMORY_NAME)
    assert peak_memory <= expect_peak_memory * (1 + TOELERANCE)
