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
import os

import numpy as np
import pytest

from tests.st.networks.utils import get_num_from_log

DATASET_PATH = "/home/workspace/mindspore_dataset/llama2/wiki4096"
MODEL_PATH = "/home/workspace/mindspore_ckpt/ckpt/llama2/llama_tiny.ckpt"
cur_path = os.path.split(os.path.realpath(__file__))[0]
TOELERANCE = 5e-2


def check_result(sh_path, exp_res):
    """
    check method to get result
    """
    static_memory = get_num_from_log(f"{sh_path}/llama_finetune*/finetune_llama_log*log", "Total Static Memory size:")
    dyn_memory = get_num_from_log(f"{sh_path}/llama_finetune*/finetune_llama_log*log", "Total Dynamic memory size:")
    peak_memory = get_num_from_log(f"{sh_path}/llama_finetune*/finetune_llama_log*log", "Actual peak memory usage:")

    actual_throughout = get_num_from_log(f"{sh_path}/llama_finetune*/finetune_llama_log*log", "Actual Throughout is:")
    loss = get_num_from_log(f"{sh_path}/llama_finetune*/finetune_llama_log*log", "Final loss is:", is_loss=True)

    EXP_STATIC_MEM, EXP_DYN_MEM, EXP_PEAK_MEM, EXP_THROUGHOUT, EXP_LOSS = exp_res

    assert static_memory <= EXP_STATIC_MEM * (1 + TOELERANCE)
    assert dyn_memory <= EXP_DYN_MEM * (1 + TOELERANCE)
    assert peak_memory <= EXP_PEAK_MEM * (1 + TOELERANCE)
    assert actual_throughout >= EXP_THROUGHOUT * (1 - TOELERANCE)

    np.testing.assert_allclose(loss, EXP_LOSS, rtol=5e-3)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.platform_x86_ascend910b_training
@pytest.mark.env_single
def test_llama_data_parallel():
    """
    Feature: Llama pure data parallel in 8p test
    Description: Test Llama 8p training, check loss in 20 steps, NPU memory, throughout.
    Expectation: loss stable in 0.5% range, memory smaller than ceiling about 5%, throughout larger than floor about 5%
    """
    ret = os.system(f"sh {cur_path}/run_semi_parallel_llama_train.sh llama_dp.yaml {DATASET_PATH} {MODEL_PATH}")
    assert ret == 0

    exp_loss = [10.54262, 8.973954, 8.599167, 7.848184, 7.724254, 7.4939404, 7.294574, 7.175793, 7.1397295, 6.996922]
    exp_res = (2927, 3880, 6807, 4.88, exp_loss)
    check_result(cur_path, exp_res)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.platform_x86_ascend910b_training
@pytest.mark.env_single
def test_llama_gradient_accumulate_steps():
    """
    Feature: Llama data parallel, model parallel with half optimizer cut and with accumulating gradient step in 8p test
    Description: Test Llama 8p training, check loss in 20 steps, NPU memory, throughout.
    Expectation: loss stable in 0.5% range, memory smaller than ceiling about 5%, throughout larger than floor about 5%
    """
    ret = os.system(f"sh {cur_path}/run_semi_parallel_llama_train.sh llama_accum.yaml {DATASET_PATH} {MODEL_PATH}")
    assert ret == 0

    exp_loss = [10.542631, 9.146086, 8.667812, 8.003154, 7.700376, 7.480866, 7.269780, 7.160782, 7.128447, 6.995056]
    exp_res = (5335, 3179, 8514, 2.73, exp_loss)
    check_result(cur_path, exp_res)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.platform_x86_ascend910b_training
@pytest.mark.env_single
def test_llama_data_parallel_optim_cut_steps():
    """
    Feature: Llama pure data parallel with half optimizer cut in 8p test
    Description: Test Llama 8p training, check loss in 20 steps, NPU memory, throughout.
    Expectation: loss stable in 0.5% range, memory smaller than ceiling about 5%, throughout larger than floor about 5%
    """
    ret = os.system(f"sh {cur_path}/run_semi_parallel_llama_train.sh llama_dp_optim_cut.yaml "
                    f"{DATASET_PATH} {MODEL_PATH}")
    assert ret == 0

    exp_loss = [10.542621, 8.974469, 8.59789, 7.8494844, 7.7248745, 7.493914, 7.294526, 7.1765966, 7.141311, 7.0000362]
    exp_res = (3860, 4122, 7983, 3.19, exp_loss)
    check_result(cur_path, exp_res)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.platform_x86_ascend910b_training
@pytest.mark.env_single
def test_llama_pipeline_parallel():
    """
    Feature: Llama pipeline parallel in lazyinline mode in 8p test
    Description: Test Llama 8p training, check loss in 20 steps, NPU memory, throughout.
    Expectation: loss stable in 0.5% range, memory smaller than ceiling about 5%, throughout larger than floor about 5%,
    compile time less than 200% of itself.
    """
    ret = os.system(f"sh {cur_path}/run_semi_parallel_llama_train.sh llama_pp.yaml {DATASET_PATH} {MODEL_PATH}")
    assert ret == 0

    compile_time = get_num_from_log(f"{cur_path}/llama_finetune*/finetune_llama_log*log", "Compile time:")
    assert compile_time < 132

    exp_loss = [10.542657852172852, 9.260196685791016, 8.720663070678711, 8.171142578125, 7.781005382537842,
                7.559356212615967, 7.296465873718262, 7.206233024597168, 7.128479957580566, 7.019670486450195]
    exp_res = (4644, 1020.5, 5356, 3.18, exp_loss)
    check_result(cur_path, exp_res)
