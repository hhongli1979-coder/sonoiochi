import copy
import numpy as np
import mindspore as ms
import pytest
from tests.st.common.multi_process_actuator import run_cases_multi_process, get_max_worker
from tests.mark_utils import arg_mark
from tests.st.ops import (
    test_dynamic_quant,
    test_func_conv2d,
    test_matmul_conv_hf32,
    test_mint_avg_pool2d,
    test_mint_conv_transpose2d,
    test_mint_isinf,
    test_mint_isneginf,
    test_mint_max_pool2d,
    test_mint_nansum,
    test_moeffn,
    test_nn_conv2d,
    test_ops_adaptive_avg_pool1d,
    test_ops_add_layer_norm,
    test_ops_add_rms_norm,
    test_ops_apply_rotary_pos_emb,
    test_ops_concat,
    test_ops_conv2d,
    test_ops_conv3d_ext,
    test_ops_dropout_ext,
    test_ops_embedding_feature_mapping,
    test_ops_expm1,
    test_ops_flash_attention_score,
    test_ops_speed_fusion_attention,
    test_ops_fold,
    test_ops_gcd,
    test_ops_gelu,
    test_ops_generate_eod_mask_v2,
    test_ops_hardswish,
    test_ops_histc_ext,
    test_ops_index_fill_scalar,
    test_ops_index_fill_tensor,
    test_ops_index,
    test_ops_inplace_addmm,
    test_ops_inplace_index_put,
    test_ops_prompt_flash_attention,
    test_ops_rms_norm,
    test_ops_rotary_position_embedding,
    test_ops_rotated_iou,
    test_ops_smooth_l1_loss,
    test_ops_squeeze,
    test_ops_svd,
    test_ops_swiglu,
    test_ops_transpose,
    test_ops_unbind,
    test_ops_unfold,
    test_ops_upsample_nearest,
    test_ops_var,
)
from tests.st.mint import (
    test_addmv,
    test_cdist,
    test_diff,
    test_float_power,
    test_multinomial,
    test_nan_to_num,
    test_nn_linear,
    test_nn_AvgPool3d,
    test_nn_kldivloss,
    test_matmul,
)

ops_group_cases_registry_level0 = [
    # '''
    # cases in this registry will be running as level0 group cases on gate
    # args:
    #     case_func(python function): case function to run
    #     platform(tuple(str)): use ascend or AlanA2G
    #     memory(int): memory will be used during case running
    #     parameter(tuple(tuple(any))): a parameter list for cases, support muti-parameters
    # '''
    [test_func_conv2d.test_conv2d_binary_cases, ("AlanA2G",), 246, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_func_conv2d.test_ops_conv2d_padding_same, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_matmul_conv_hf32.test_hf32, ("AlanA2G",), 4, (("KBK", "PYBOOST"),)],
    [test_mint_avg_pool2d.test_avg_pool2d_and_double_backward, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_mint_conv_transpose2d.test_conv_transpose2d_hf32, ("AlanA2G",), 4, (("KBK", "PYBOOST"),)],
    [test_mint_isinf.test_net_2d_float32, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_mint_isneginf.test_net_2d_float32, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_mint_max_pool2d.test_ops_max_pool2d_forward_return_indices, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_mint_max_pool2d.test_ops_max_pool2d_forward_without_return_indices, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_mint_nansum.test_mint_nansum, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_moeffn.test_ffn_forward_net, ("AlanA2G",), 16, None],
    [test_moeffn.test_ffn_forward_mode, ("AlanA2G",), 16, (('KBK', 'pynative'),)],
    [test_nn_conv2d.test_nn_conv2d_default, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_nn_conv2d.test_nn_conv2d_padding_same, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_adaptive_avg_pool1d.test_adaptive_avg_pool1d, ("AlanA2G",), 32, (('pynative', 'KBK'),)],
    [test_ops_add_layer_norm.test_add_layer_norm, ("AlanA2G",), 72,
     ((ms.float32, ms.float16, ms.bfloat16), (ms.GRAPH_MODE, ms.PYNATIVE_MODE), (True, False))],
    [test_ops_add_rms_norm.test_add_rms_norm_forward_backward, ("AlanA2G",), 32, (('pynative', 'KBK'),)],
    [test_ops_apply_rotary_pos_emb.test_apply_rotary_pos_emb_case0, ("AlanA2G",), 86, (('GE',),)],
    [test_ops_conv2d.test_conv2d_forward, ("AlanA2G",), 8, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_conv3d_ext.test_ops_conv3d_default, ("AlanA2G",), 32, ((ms.PYNATIVE_MODE, ms.GRAPH_MODE),)],
    [test_ops_conv3d_ext.test_ops_conv3d_batchfy, ("AlanA2G",), 32, ((ms.PYNATIVE_MODE, ms.GRAPH_MODE),)],
    [test_ops_dropout_ext.test_func_dropout_normal, ("AlanA2G",), 512,
     (('kbk', 'pynative'), (np.float16, np.float32))],
    [test_ops_dropout_ext.test_nn_DropoutExt_normal, ("AlanA2G",), 4, (('kbk', 'pynative'),)],
    [test_ops_embedding_feature_mapping.test_embedding_feature_mapping_test, ("AlanA2G",), 4, None],
    [test_ops_expm1.test_ops_expm1_normal, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_flash_attention_score.test_ops_flash_attention_score, ("AlanA2G",), 36,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (ms.float16, ms.bfloat16))],
    [test_ops_speed_fusion_attention.test_speed_fusion_attention_normal, ("AlanA2G",), 38, ((ms.PYNATIVE_MODE,),)],
    [test_ops_fold.test_fold, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_gcd.test_ops_gcd_binary_cases, ("AlanA2G",), 26, (("pynative", "KBK", "GRAPH"),)],
    [test_ops_generate_eod_mask_v2.test_generate_eod_mask_v2, ("AlanA2G",), 62, (("KBK", "PYBOOST"),)],
    [test_ops_hardswish.test_ops_hardswish_normal, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_histc_ext.test_ops_histc_ext_normal, ("AlanA2G",), 36, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_index_fill_scalar.test_ops_index_fill_scalar, ("AlanA2G",), 4, (("pynative", "KBK"),)],
    [test_ops_index_fill_tensor.test_ops_index_fill_tensor, ("AlanA2G",), 4, (("pynative", "KBK"),)],
    [test_ops_index.test_ops_index_forward, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_index.test_ops_index_backward, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_inplace_addmm.test_inplace_addmm, ("AlanA2G",), 4, ((ms.float32, ms.float16),)],
    [test_ops_inplace_index_put.test_inplace_index_put_forward, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_inplace_index_put.test_inplace_index_put_backward, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_prompt_flash_attention.test_ops_prompt_flash_attention_normal, ("AlanA2G",), 38,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (ms.float16, ms.bfloat16), ("BSH", "BNSD"))],
    [test_ops_rms_norm.test_rms_norm_forward, ("AlanA2G",), 16,
     (('pynative', 'KBK'), (np.float32, np.float16))],
    [test_ops_rotary_position_embedding.test_ops_rotary_position_embedding, ("AlanA2G",), 36,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (ms.float32, ms.float16, ms.bfloat16), (0, 1))],
    [test_ops_rotated_iou.test_ops_rotated_iou_binary_cases, ("AlanA2G",), 4, ((ms.PYNATIVE_MODE,),)],
    [test_ops_smooth_l1_loss.test_ops_smooth_l1_loss_normal, ("AlanA2G",), 4,
     (("pynative", "KBK", "graph"), ("mean", "sum", "none"))],
    [test_ops_squeeze.test_ops_squeeze_normal, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_svd.test_ops_svd_normal, ("AlanA2G",), 4,
     (('pynative', 'kbk', 'ge'), (np.float32, np.float64, np.complex64, np.complex128))],
    [test_ops_svd.test_ops_svd_selfcases, ("AlanA2G",), 4, (('pynative', 'kbk', 'ge'), (np.float32,))],
    [test_ops_swiglu.test_ops_swiglu_normal, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (0, 2, -1))],
    [test_ops_transpose.test_ops_transpose_normal, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_unbind.test_ops_unbind_forward, ("AlanA2G",), 3, (('pynative',),)],
    [test_ops_unbind.test_ops_unbind_backward, ("AlanA2G",), 8, (('pynative',),)],
    [test_ops_unfold.test_unfold, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_upsample_nearest.test_upsample_nearest, ("AlanA2G",), 4, (("GRAPH_MODE_O0", "PYNATIVE_MODE"),)],
    [test_ops_var.test_ops_var_normal, ("AlanA2G",), 4, (('pynative', 'KBK'),)],
    [test_diff.test_ops_diff_binary_cases, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_float_power.test_float_power_tensor_tensor_forward, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (np.float32, np.float64))],
    [test_float_power.test_float_power_tensor_tensor_backward, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (np.float32,))],
    [test_float_power.test_float_power_tensor_scalar_forward, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (np.float32, np.float64))],
    [test_float_power.test_float_power_tensor_scalar_backward, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (np.float32,))],
    [test_float_power.test_float_power_scalar_tensor_forward, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (np.float32, np.float64))],
    [test_float_power.test_float_power_scalar_tensor_backward, ("AlanA2G",), 4,
     ((ms.GRAPH_MODE, ms.PYNATIVE_MODE), (np.float32,))],
    [test_multinomial.test_multinomial_std, ("AlanA2G",), 4, (('pynative', 'KBK',),)],
    [test_nan_to_num.test_nan_to_num_std, ("AlanA2G",), 32, (('pynative', 'KBK'),)],
    [test_nn_linear.test_mint_nn_linear_binary_cases_910b, ("AlanA2G",), 21, (("pynative", "KBK"),)],
    [test_nn_AvgPool3d.test_mint_avg_pool3d_binary_cases, ("AlanA2G",), 20, (("pynative", "KBK"),)],
    [test_addmv.test_mint_addmv_normal, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE,),)],
    [test_cdist.test_mint_cdist_binary_cases, ("AlanA2G",), 4, (("KBK", "GRAPH"),)],
    [test_matmul.test_matmul_binary_cases, ("AlanA2G",), 282, (("pynative", "KBK"),)],
    [test_nn_kldivloss.test_mint_nn_kldivloss_normal, ("AlanA2G",), 4, (('pynative', 'KBK'),)],
]


ops_group_cases_registry_level1 = [
    # '''
    # cases in this registry will be running as level0 group cases on gate
    # args:
    #     case_func(python function): case function to run
    #     platform(tuple(str)): use ascend or AlanA2G
    #     memory(int): memory will be used during case running
    #     parameter(tuple(tuple(any))): a parameter list for cases, support muti-parameters
    # '''
    [test_dynamic_quant.test_dynamic_quant_f16, ("AlanA2G",), 16, (("KBK"),)],
    [test_dynamic_quant.test_dynamic_quant_bf16, ("AlanA2G",), 16, (("KBK"),)],
    [test_func_conv2d.test_ops_conv2d_default, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_func_conv2d.test_conv2d_with_bf16, ("AlanA2G",), 4, None],
    [test_func_conv2d.test_conv2d_backward, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_func_conv2d.test_conv2d_vmap, ("AlanA2G",), 4, ((ms.GRAPH_MODE, ms.PYNATIVE_MODE),)],
    [test_ops_concat.test_concat_binary_cases, ("AlanA2G",), 1172, (('pynative', 'kbk'),)],
    [test_ops_gelu.test_ops_gelu_binary_cases, ("AlanA2G",), 968, (('pynative', 'kbk', 'ge'),)],
    [test_nn_kldivloss.test_mint_nn_kldivloss_broadcast, ("AlanA2G",), 4, (('pynative', 'KBK'),)],
]


def ops_group_cases_process(platform, level):
    '''
    group cases main process
    args:
        platform(str[ascend, AlanA2G]): platform of mindspore
        level(str[level0, level1]): case level of gate
    '''
    def run_group_cases(group_id, group_cases, memory_used, memory_threshold):
        msg = f"\nops group_cases_{group_id} start to running, all cases are below:\n"
        for case in group_cases:
            msg += f"case: {case}\n"
        msg += f"ops group_cases_{group_id} total running memory: {memory_used}M, memory threshold: {memory_threshold}M"
        print(msg)

        all_result = True
        result = run_cases_multi_process(group_cases)
        msg = f"group_cases_{group_id} have all been run, results of sub cases are below:\n"
        for ret in result:
            if ret[1]:
                msg += f"case: {ret[0]} pass.\n"
            else:
                msg += f"case: {ret[0]} fail.\n"
                all_result = False
        print(msg)
        assert all_result

    def get_param_list(rest_params, tmp_params, params_list):
        if rest_params == ():
            params_list.append(tmp_params)
            return
        params = rest_params[0:1][0]
        for param in params:
            new_params = copy.deepcopy(tmp_params)
            new_params.append(param)
            get_param_list(rest_params[1:], new_params, params_list)

    ops_group_cases_registry = {
        "level0": ops_group_cases_registry_level0,
        "level1": ops_group_cases_registry_level1,
    }

    memory_threshold_registry = {
        "AlanA2G": 51200
    }

    memory_used = 0
    group_id = 0
    group_cases = []
    max_group_cases = get_max_worker()
    memory_threshold = memory_threshold_registry.get(platform)
    print(f"\nplatform: {platform}, max workers: {max_group_cases}, memory threshold: {memory_threshold}M")

    for idx, case in enumerate(ops_group_cases_registry[level]):
        case_func = case[0]
        case_plat = case[1]
        case_mem = case[2]
        case_para = case[3]

        if platform not in case_plat:
            continue
        if case_para is not None:
            tmp_params = []
            params_list = []
            get_param_list(case_para, tmp_params, params_list)
            for param in params_list:
                if memory_used + case_mem > memory_threshold or len(group_cases) == max_group_cases:
                    run_group_cases(group_id, group_cases, memory_used, memory_threshold)
                    group_id += 1
                    group_cases = []
                    memory_used = 0
                sub_case = (case_func, *param)
                group_cases.append(sub_case)
                memory_used += case_mem
        else:
            if memory_used + case_mem > memory_threshold or len(group_cases) == max_group_cases:
                run_group_cases(group_id, group_cases, memory_used, memory_threshold)
                group_id += 1
                group_cases = []
                memory_used = 0
            sub_case = (case_func,)
            group_cases.append(sub_case)
            memory_used += case_mem
        if  idx == len(ops_group_cases_registry[level]) - 1:
            run_group_cases(group_id, group_cases, memory_used, memory_threshold)


@arg_mark(plat_marks=['platform_AlanA2G'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.no_taskset
def test_ops_group_case_AlanA2G_level0():
    """
    Feature: test all level0 cases on AlanA2G
    Description: AlanA2G level0 cases on gate
    Expectation: success
    """
    ops_group_cases_process("AlanA2G", "level0")


@arg_mark(plat_marks=['platform_AlanA2G'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.no_taskset
def test_ops_group_case_AlanA2G_level1():
    """
    Feature: test all level1 cases on AlanA2G
    Description: AlanA2G level0 cases on gate
    Expectation: success
    """
    ops_group_cases_process("AlanA2G", "level1")
