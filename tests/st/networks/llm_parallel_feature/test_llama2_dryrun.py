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

# 1. copy mindformers to corresponding folder
# 2. replace parts of value in yaml through replace_config func
# 3. run st in dryrun mode

import os
from tests.st.networks.llm_parallel_feature.utils import prepare_testcase_env, check_log, LLMConfig, log_path_preprocess

from tests.mark_utils import arg_mark

MF_COMMIT_ID = "73fa80658"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_dp2mp4pp1_recompute():
    """
    Feature: test llama2 dp2mp4pp1 full_recompute
    Description: test llama2 dp2mp4pp1 full_recompute
    Expectation: st pass
    """
    case_name = "llama2_dp2mp4pp1_recompute"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2, model_parallel=4,
                              enable_parallel_optimizer=False, batch_size=4, vocab_emb_dp=False)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 8 {rank_list} {file_path} {output_file} {case_name}")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_dp4mp4pp1op_recompute():
    """
    Feature: test llama2 dp4mp4pp1op full_recompute
    Description: test llama2 dp4mp4pp1op full_recompute
    Expectation: st pass
    """
    case_name = "llama2_dp4mp4pp1op_recompute"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=4, model_parallel=4,
                              recompute=True, batch_size=2, vocab_emb_dp=False)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name}")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp4pp1op_grad_accu():
    """
    Feature: test llama2 cell_dp2mp4pp1op_grad_accu
    Description: test llama2 cell_dp2mp4pp1op_grad_accu
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp4pp1op_grad_accu"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2, model_parallel=4,
                              gradient_accumulation_steps=4, batch_size=1,
                              recompute=False)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 8 {rank_list} {file_path} {output_file} {case_name} no_pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp4pp2vpp4op_1f1b():
    """
    Feature: test llama2 cell_dp2mp4pp1op_grad_accu
    Description: test llama2 cell_dp2mp4pp1op_grad_accu
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp4pp2vpp4op_1f1b"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2, model_parallel=4, pipeline_stage=2,
                              micro_batch_num=2, batch_size=2, pp_interleave_num=4,
                              pipeline_interleave=True, pipeline_scheduler="1f1b",
                              num_layers=8, recompute=False)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name} pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp1pp2vpp2cp4_1f1b_select_recompute():
    """
    Feature: test llama2 cell_dp2mp4pp1op_grad_accu
    Description: test llama2 cell_dp2mp4pp1op_grad_accu
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp1pp2vpp2cp4_1f1b_select_recompute"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2, model_parallel=1, pipeline_stage=2,
                              micro_batch_num=4, batch_size=1, pp_interleave_num=2,
                              pipeline_interleave=True, pipeline_scheduler="1f1b",
                              num_layers=4, context_parallel=4, select_recompute=True,
                              recompute=True, enable_parallel_optimizer=False)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name} pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp4pp2_fgi():
    """
    Feature: test llama2 cell_dp2mp4pp2_fgi
    Description: test llama2 cell_dp2mp4pp2_fgi
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp4pp2_fgi"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2, model_parallel=4, pipeline_stage=2,
                              recompute=False, batch_size=1, vocab_emb_dp=False,
                              fine_grain_interleave=2, micro_batch_num=4,
                              use_seq_parallel=True, enable_parallel_optimizer=False)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name} pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp1pp2cp4_fgi_grad_accu_select_recompute():
    """
    Feature: test llama2 cell_dp2mp4pp2_fgi
    Description: test llama2 cell_dp2mp4pp2_fgi
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp1pp2cp4_fgi_grad_accu_select_recompute"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2, model_parallel=1, pipeline_stage=2,
                              recompute=True, select_recompute=True, batch_size=1, vocab_emb_dp=False,
                              micro_batch_num=4, fine_grain_interleave=2,
                              enable_parallel_optimizer=False, context_parallel=4)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name} pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp2pp1opcp2_fgi_grad_accu():
    """
    Feature: test llama2 cell_dp2mp4pp2_fgi
    Description: test llama2 cell_dp2mp4pp2_fgi
    Expectation: st pass
    """
    case_name = "llama2_dp2mp2pp1opcp2_fgi_grad_accu"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2, model_parallel=2, pipeline_stage=1,
                              recompute=False, batch_size=1, vocab_emb_dp=False,
                              gradient_accumulation_steps=4, fine_grain_interleave=2,
                              context_parallel=2)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 8 {rank_list} {file_path} {output_file} {case_name} no_pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)
