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
import pytest
from tests.st.networks.llm_parallel_feature.utils import prepare_testcase_env, check_log, LLMConfig, \
    log_path_preprocess, graph_path_preprocess, check_peak_memory, check_compile_time, check_graph, \
    check_node_strategy, check_param_shape, check_node_dependency_backward_search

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
    llama2_config = LLMConfig(case_name=case_name, data_parallel=2, model_parallel=4,
                              enable_parallel_optimizer=False, batch_size=4, vocab_emb_dp=False,
                              parallel_speed_up_json={
                                  'matmul_grad_comm_overlap': 'true'})
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 8 {rank_list} {file_path} {output_file} {case_name}")
    check_pair = {"Training Over": 1}
    real_graph_path = graph_path_preprocess(llama2_config.save_graphs_path, rank_list)
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    graph_path = real_graph_path[0]
    attrs_check_pairs = {"recompute: Bool(1)": 18}
    validate_name = "18_validate_0776.ir"
    check_graph(graph_path, validate_name, attrs_check_pairs)
    gather_strategy_check_pairs = {"PrimFunc_Gather": {"CNode_625": "((4, 1), (2, 1))"}}
    check_node_strategy(graph_path, validate_name, gather_strategy_check_pairs)
    for log_path in real_log_path:
        check_log(log_path, check_pair)
        check_peak_memory(log_path, "10213")
        check_compile_time(log_path, 15)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_dp4mp4pp1op_recompute():
    """
    Feature: test llama2 dp4mp4pp1op full_recompute
    Description: test llama2 dp4mp4pp1op full_recompute
    Expectation: st pass
    """
    case_name = "llama2_dp4mp4pp1op_recompute"
    rank_list = "0"
    llama2_config = LLMConfig(case_name=case_name, data_parallel=4, model_parallel=4,
                              recompute=True, batch_size=2, vocab_emb_dp=False,
                              parallel_speed_up_json={
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true'})
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name}")
    check_pair = {"Training Over": 1}
    real_graph_path = graph_path_preprocess(llama2_config.save_graphs_path, rank_list)
    validate_name = "18_validate_0706.ir"
    step_parallel_end_name = "step_parallel_end_0146.ir"
    graph_path = real_graph_path[0]
    attrs_check_pairs = {", recompute: Bool(1)": 206}
    check_graph(graph_path, "18_validate_0706.ir", attrs_check_pairs)
    gather_strategy_check_pairs = {"PrimFunc_Gather": {"CNode_625": "((4, 1), (4, 1))"}}
    check_node_strategy(graph_path, validate_name, gather_strategy_check_pairs)
    param_opt_shape_check_pairs = {"layers.0.attention.wq.weight": "(256, 4096)",
                                   "layers.0.attention.wk.weight": "(256, 4096)",
                                   "layers.0.attention.wv.weight": "(256, 4096)"}
    check_param_shape(graph_path, step_parallel_end_name, 100, param_opt_shape_check_pairs)
    # TODO: allgather + load
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)
        check_peak_memory(log_path, "3860")
        check_compile_time(log_path, 15)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp4pp1op_grad_accu():
    """
    Feature: test llama2 cell_dp2mp4pp1op_grad_accu
    Description: test llama2 cell_dp2mp4pp1op_grad_accu
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp4pp1op_grad_accu"
    rank_list = "0"
    llama2_config = LLMConfig(case_name=case_name, data_parallel=2, model_parallel=4,
                              gradient_accumulation_steps=4, batch_size=1,
                              recompute=False,
                              parallel_speed_up_json={
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true'})
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 8 {rank_list} {file_path} {output_file} {case_name} no_pp")
    check_pair = {"Training Over": 1}
    step_parallel_end_name = "step_parallel_end_0146.ir"
    validate_name = "18_validate_0750.ir"
    ops_check_pairs = {"VirtualAssignAdd": 39}
    graph_path = graph_path_preprocess(llama2_config.save_graphs_path, rank_list)[0]
    check_graph(graph_path, step_parallel_end_name, ops_check_pairs)
    gather_strategy_check_pairs = {"PrimFunc_Gather": {"298_output": "((1, 1), (2, 1))"}}
    check_node_strategy(graph_path, validate_name, gather_strategy_check_pairs)
    param_opt_shape_check_pairs = {"_model.layers.0.attention.wq.weight": "(512, 4096)",
                                   "_model.layers.0.attention.wk.weight": "(512, 4096)",
                                   "_model.layers.0.attention.wv.weight": "(512, 4096)",
                                   "accu_grads.model.layers.0.attention.wq.weight": "(1024, 4096)",
                                   "accu_grads.model.layers.0.attention.wk.weight": "(1024, 4096)",
                                   "accu_grads.model.layers.0.attention.wv.weight": "(1024, 4096)"}
    param1_dependency_list = ["CNode_198", 0, "_MicroStepAllGather"]
    param2_dependency_list = ["CNode_198", 4, "_MicroStepAllGather"]
    check_node_dependency_backward_search(graph_path, step_parallel_end_name, 150, param1_dependency_list)
    check_node_dependency_backward_search(graph_path, step_parallel_end_name, 150, param2_dependency_list)
    check_param_shape(graph_path, step_parallel_end_name, 100, param_opt_shape_check_pairs)
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)
        check_peak_memory(log_path, "7151")
        check_compile_time(log_path, 15)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp4pp2vpp4op_1f1b():
    """
    Feature: test llama2 cell_dp2mp4pp1op_grad_accu
    Description: test llama2 cell_dp2mp4pp1op_grad_accu
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp4pp2vpp4op_1f1b"
    rank_list = "0,8"
    llama2_config = LLMConfig(case_name, data_parallel=2, model_parallel=4, pipeline_stage=2,
                              micro_batch_num=2, batch_size=2, pp_interleave_num=4,
                              pipeline_interleave=True, pipeline_scheduler="1f1b",
                              num_layers=8, recompute=False,
                              parallel_speed_up_json={
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true'})
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name} pp")
    graph_path = graph_path_preprocess(llama2_config.save_graphs_path, rank_list)
    # stage 1
    ops_check_pairs_0 = {"VirtualAssignAdd": 74}
    validate_name = "18_validate_0876.ir"
    step_parallel_end_name = "step_parallel_end_0163.ir"
    gather_strategy_check_pairs = {"PrimFunc_Gather": {"CNode_1671": "((4, 1), (2, 1))"}}
    param_opt_shape_check_pairs = {"_model.layers.0.attention.wq.weight": "(512, 4096)",
                                   "_model.layers.0.attention.wk.weight": "(512, 4096)",
                                   "_model.layers.0.attention.wv.weight": "(512, 4096)",
                                   "accu_grads.model.layers.0.attention.wq.weight": "(1024, 4096)",
                                   "accu_grads.model.layers.0.attention.wk.weight": "(1024, 4096)",
                                   "accu_grads.model.layers.0.attention.wv.weight": "(1024, 4096)"}
    check_graph(graph_path[0], step_parallel_end_name, ops_check_pairs_0)
    check_param_shape(graph_path[0], validate_name, 100, param_opt_shape_check_pairs)
    check_node_strategy(graph_path[0], validate_name, gather_strategy_check_pairs)
    dependency_list_0_0 = ["CNode_1228", 0, "_MicroStepAllGather"]
    dependency_list_0_1 = ["CNode_1228", 3, "_MicroStepAllGather"]
    check_node_dependency_backward_search(graph_path[0], step_parallel_end_name, 100, dependency_list_0_0)
    check_node_dependency_backward_search(graph_path[0], step_parallel_end_name, 100, dependency_list_0_1)
    # stage 1
    step_parallel_end_name_1 = "step_parallel_end_0146.ir"
    ops_check_pairs_1 = {"VirtualAssignAdd": 76}
    check_graph(graph_path[1], step_parallel_end_name_1, ops_check_pairs_1)
    check_param_shape(graph_path[0], validate_name, 100, param_opt_shape_check_pairs)
    dependency_list_1_0 = ["CNode_1237", 0, "_MicroStepAllGather"]
    dependency_list_1_1 = ["CNode_1237", 3, "_MicroStepAllGather"]
    check_node_dependency_backward_search(graph_path[1], step_parallel_end_name_1, 100, dependency_list_1_0)
    check_node_dependency_backward_search(graph_path[1], step_parallel_end_name_1, 100, dependency_list_1_1)
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)
        check_compile_time(log_path, 15)
    check_peak_memory(real_log_path[0], "8177")
    check_peak_memory(real_log_path[1], "8186")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp1pp2vpp2cp4_1f1b_select_recompute():
    """
    Feature: test llama2 cell_dp2mp4pp1op_grad_accu
    Description: test llama2 cell_dp2mp4pp1op_grad_accu
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp1pp2vpp2cp4_1f1b_select_recompute"
    rank_list = "0,8"
    llama2_config = LLMConfig(case_name, data_parallel=2, model_parallel=1, pipeline_stage=2,
                              micro_batch_num=4, batch_size=1, pp_interleave_num=2,
                              pipeline_interleave=True, pipeline_scheduler="1f1b",
                              num_layers=4, context_parallel=4, select_recompute=True,
                              recompute=True, enable_parallel_optimizer=False,
                              parallel_speed_up_json={
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true',
                                  'recompute_allgather_overlap_fagrad': 'true'})
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    graph_path = graph_path_preprocess(llama2_config.save_graphs_path, rank_list)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    # stage0
    validate_name = "18_validate_0789.ir"
    gather_strategy_check_pairs = {"PrimFunc_Gather": {"CNode_1022": "((4, 1), (2, 1))"}}
    dependency_list_key_0 = ["AllGather(%48)", 0, "PrimFunc_MatMul"]
    dependency_list_value_0 = ["AllGather(%56)", 0, "PrimFunc_MatMul"]
    attrs_check_pairs = {"recompute: Bool(1)": 288, "recompute_ag_grad_rs_depend": 4}
    check_node_strategy(graph_path[0], validate_name, gather_strategy_check_pairs)
    check_graph(graph_path[0], validate_name, attrs_check_pairs)
    check_node_dependency_backward_search(graph_path[0], validate_name, 100, dependency_list_key_0)
    check_node_dependency_backward_search(graph_path[0], validate_name, 100, dependency_list_value_0)
    # stage1
    validate_name_1 = "18_validate_0793.ir"
    dependency_list_key_1 = ["AllGather(%42)", 0, "PrimFunc_MatMul"]
    dependency_list_value_1 = ["AllGather(%46)", 0, "PrimFunc_MatMul"]
    attrs_check_pairs_1 = {"recompute: Bool(1)": 285, "recompute_ag_grad_rs_depend": 4}
    check_graph(graph_path[1], validate_name_1, attrs_check_pairs_1)
    check_node_dependency_backward_search(graph_path[1], validate_name_1, 100, dependency_list_key_1)
    check_node_dependency_backward_search(graph_path[1], validate_name_1, 100, dependency_list_value_1)
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name} pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)
        check_compile_time(log_path, 15)
    check_peak_memory(real_log_path[0], "10213")
    check_peak_memory(real_log_path[1], "10213")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp1pp2vpp2cpring_1f1b_recompute():
    """
    Feature: test llama2 cell_dp2mp1pp2vpp2cpring_1f1b_recompute
    Description: test llama2 cell_dp2mp1pp2vpp2cpring_1f1b_recompute
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp1pp2vpp2cpring_1f1b_recompute"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2,
                              model_parallel=1,
                              pipeline_stage=2, micro_batch_num=2,
                              pp_interleave_num=2, pipeline_interleave=True, pipeline_scheduler="1f1b",
                              batch_size=1,
                              context_parallel=4,
                              parallel_speed_up_json={
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true'},
                              recompute=True)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name} pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp1pp2vpp2cpulysse_1f1b_select_recompute():
    """
    Feature: test llama2 cell_dp2mp1pp2vpp2cpulysse_1f1b_select_recompute
    Description: test llama2 cell_dp2mp1pp2vpp2cpulysse_1f1b_select_recompute
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp1pp2vpp2cpulysse_1f1b_select_recompute"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2,
                              model_parallel=1,
                              pipeline_stage=2, micro_batch_num=2,
                              pp_interleave_num=2, pipeline_interleave=True, pipeline_scheduler="1f1b",
                              batch_size=1,
                              context_parallel=4,
                              parallel_speed_up_json={
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true'},
                              select_recompute=True)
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
                              use_seq_parallel=True, enable_parallel_optimizer=False,
                              parallel_speed_up_json={'matmul_grad_comm_overlap': 'true'})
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
                              enable_parallel_optimizer=False, context_parallel=4,
                              parallel_speed_up_json={'matmul_grad_comm_overlap': 'true'})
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
                              context_parallel=2,
                              parallel_speed_up_json={
                                  'matmul_grad_comm_overlap': 'true',
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true',
                                  'dataset_broadcast_opt_level': 3}, )
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 8 {rank_list} {file_path} {output_file} {case_name} no_pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp2pp2vpp4opcp2_1f1b_grad_accu():
    """
    Feature: test llama2 cell_dp2mp2pp2vpp4opcp2_1f1b_grad_accu
    Description: test llama2 cell_dp2mp2pp2vpp4opcp2_1f1b_grad_accu
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp2pp2vpp4opcp2_1f1b_grad_accu"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2,
                              model_parallel=2,
                              pipeline_stage=2, micro_batch_num=2,
                              pp_interleave_num=4, pipeline_interleave=True, pipeline_scheduler="1f1b",
                              batch_size=1,
                              context_parallel=2,
                              vocab_emb_dp=False,
                              num_layers=8,
                              parallel_speed_up_json={
                                  'matmul_grad_comm_overlap': 'true',
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true',
                                  'dataset_broadcast_opt_level': 3},
                              gradient_accumulation_steps=2,
                              recompute=False)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name} pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skip(reason="Scalar")
def test_llama2_dp2mp2pp2opcp2_fgi_grad_accu_select_recompute():
    """
    Feature: test llama2 dp2mp2pp2opcp2_fgi_grad_accu
    Description: test llama2 dp2mp2pp2opcp2_fgi_grad_accu
    Expectation: st pass
    """
    case_name = "llama2_dp2mp2pp2opcp2_fgi_grad_accu"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=2,
                              model_parallel=2,
                              pipeline_stage=2, micro_batch_num=2,
                              batch_size=1,
                              context_parallel=2,
                              vocab_emb_dp=False,
                              fine_grain_interleave=2,
                              parallel_speed_up_json={
                                  'matmul_grad_comm_overlap': 'true',
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true',
                                  'dataset_broadcast_opt_level': 3},
                              gradient_accumulation_steps=4,
                              select_recompute=True)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list}  {file_path} {output_file} {case_name}")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_cell_dp2mp2pp2vpp4opcp2_1f1b():
    """
    Feature: test llama2 cell_dp2mp2pp2vpp4opcp2_1f1b
    Description: test llama2 cell_dp2mp2pp2vpp4opcp2_1f1b
    Expectation: st pass
    """
    case_name = "llama2_cell_dp2mp2pp2vpp4opcp2_1f1b"
    rank_list = "0"
    llama2_config = LLMConfig(parallel_mode=2,
                              data_parallel=2,
                              model_parallel=2,
                              pipeline_stage=2, micro_batch_num=2,
                              pp_interleave_num=4, pipeline_interleave=True, pipeline_scheduler="1f1b",
                              batch_size=2,
                              context_parallel=2,
                              num_layers=8,
                              vocab_emb_dp=False,
                              parallel_speed_up9_json={
                                  'matmul_grad_comm_overlap': 'true',
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true',
                                  'dataset_broadcast_opt_level': 3},
                              gradient_accumulation_steps=2)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name} pp")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skip(reason="Scalar")
def test_llama2_dp2mp2pp2cp2_fgi_grad_accu():
    """
    Feature: test llama2 cell_dp2mp2pp2vpp4opcp2_1f1b
    Description: test llama2 cell_dp2mp2pp2vpp4opcp2_1f1b
    Expectation: st pass
    """
    case_name = "llama2_dp2mp2pp2cp2_fgi_grad_accu"
    rank_list = "0"
    llama2_config = LLMConfig(parallel_mode=2,
                              data_parallel=2,
                              model_parallel=2,
                              pipeline_stage=2, micro_batch_num=2,
                              batch_size=2,
                              context_parallel=2,
                              fine_grain_interleave=2,
                              vocab_emb_dp=False,
                              parallel_speed_up_json={
                                  'matmul_grad_comm_overlap': 'true',
                                  'enable_grad_comm_opt': 'true',
                                  'enable_opt_shard_comm_opt': 'true',
                                  'dataset_broadcast_opt_level': 3},
                              gradient_accumulation_steps=4)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name}")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_dp4mp4pp1op_recompute_2():
    """
    Feature: test llama2 dp4mp4pp1op_recompute_2
    Description: test llama2 dp4mp4pp1op_recompute_2
    Expectation: st pass
    """
    case_name = "llama2_dp4mp4pp1op_recompute_2"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=4,
                              model_parallel=4,
                              batch_size=2,
                              vocab_emb_dp=False,
                              optimizer_weight_shard_size=2,
                              parallel_speed_up_json={
                                  'enable_grad_comm_opt:': 'true',
                                  'enable_opt_shard_comm_opt:True': 'true'},
                              recompute=True)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 16 {rank_list} {file_path} {output_file} {case_name}")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_llama2_dp8mp1pp1op():
    """
    Feature: test llama2 dp8mp1pp1op
    Description: test llama2 dp8mp1pp1op
    Expectation: st pass
    """
    case_name = "llama2_dp8mp1pp1op"
    rank_list = "0"
    llama2_config = LLMConfig(data_parallel=8,
                              model_parallel=1,
                              batch_size=2)
    output_file, file_path = prepare_testcase_env(case_name, llama2_config, MF_COMMIT_ID)
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"bash {sh_path}/run_llm_dryrun.sh 8 {rank_list} {file_path} {output_file} {case_name}")
    check_pair = {"Training Over": 1}
    real_log_path = log_path_preprocess(output_file, rank_list, case_name)
    for log_path in real_log_path:
        check_log(log_path, check_pair)
