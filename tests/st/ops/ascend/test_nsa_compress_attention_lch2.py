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
# pylint: disable=unused-import
# pylint: disable=E1121
"""Test nsa_compress_attention operator accuracy comparison between MindSpore and torch_npu"""
import pytest
import torch
import numpy as np
import mindspore as ms
from mindspore import ops
from tests.mark_utils import arg_mark
from tests.st.utils import test_utils


_env_has_torch_npu = True
try:
    import torch_npu
    torch.npu.set_device(f'npu:{ms.get_context("device_id")}')
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = False
    print("torch_npu is found")
except ImportError:
    print("torch_npu not found, benchmark will use torch cpu instead")
    _env_has_torch_npu = False
torch.use_deterministic_algorithms(True)


@test_utils.run_with_cell
def nsa_compress_attention_forward_func(query, key, value, scale_value, head_num, compress_block_size,
                                        compress_stride, select_block_size, select_block_count,
                                        topk_mask=None, atten_mask=None, actual_seq_qlen=None,
                                        actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None):
    """MindSpore forward function wrapper"""
    return ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size,
                                     compress_stride, select_block_size, select_block_count,
                                     topk_mask=topk_mask, atten_mask=atten_mask,
                                     actual_seq_qlen=actual_seq_qlen,
                                     actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
                                     actual_sel_seq_kvlen=actual_sel_seq_kvlen)


def torch_npu_nsa_compress_attention_forward(query, key, value, scale_value, head_num, compress_block_size,
                                             compress_stride, select_block_size, select_block_count,
                                             topk_mask=None, atten_mask=None, actual_seq_qlen=None,
                                             actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None):
    """torch_npu forward function wrapper"""
    query = query.npu()
    key = key.npu()
    value = value.npu()
    if topk_mask is not None:
        topk_mask = topk_mask.npu()
    if atten_mask is not None:
        atten_mask = atten_mask.npu()

    attention_out, topk_indices_out, softmax_max_out, softmax_sum_out = torch_npu.npu_nsa_compress_attention(
        query, key, value, scale_value, head_num, compress_block_size, compress_stride,
        select_block_size, select_block_count, topk_mask=topk_mask, atten_mask=atten_mask,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    return attention_out.detach(), topk_indices_out.detach(), softmax_max_out.detach(), softmax_sum_out.detach()


def set_context_mode(mode):
    """Set MindSpore context mode"""
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'kbk':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level='O0')
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level='O2')


def get_top_k_mask(S1, S2):
    """Generate topk mask tensor"""
    top_k_masks = np.eye(S1, S2)
    top_k_masks[:, 0] = 1  # 首列默认选择
    top_k_masks = top_k_masks.astype(np.uint8)
    return top_k_masks


def get_ms_tensors(query_np, key_np, value_np, topk_mask_np=None, atten_mask_np=None, dtype='fp16'):
    """Convert numpy arrays to MindSpore tensors"""
    if dtype == 'fp16':
        ms_query = ms.Tensor(query_np, dtype=ms.float16) if query_np is not None else None
        ms_key = ms.Tensor(key_np, dtype=ms.float16) if key_np is not None else None
        ms_value = ms.Tensor(value_np, dtype=ms.float16) if value_np is not None else None
    else:
        ms_query = ms.Tensor(query_np, dtype=ms.bfloat16) if query_np is not None else None
        ms_key = ms.Tensor(key_np, dtype=ms.bfloat16) if key_np is not None else None
        ms_value = ms.Tensor(value_np, dtype=ms.bfloat16) if value_np is not None else None

    ms_topk_mask = ms.Tensor(topk_mask_np, dtype=ms.uint8) if topk_mask_np is not None else None
    ms_atten_mask = ms.Tensor(atten_mask_np, dtype=ms.uint8) if atten_mask_np is not None else None

    return ms_query, ms_key, ms_value, ms_topk_mask, ms_atten_mask


def get_torch_tensors(query_np, key_np, value_np, topk_mask_np=None, atten_mask_np=None, dtype='fp16'):
    """Convert numpy arrays to PyTorch tensors"""
    if dtype == 'fp16':
        pt_query = torch.tensor(query_np, dtype=torch.float16) if query_np is not None else None
        pt_key = torch.tensor(key_np, dtype=torch.float16) if key_np is not None else None
        pt_value = torch.tensor(value_np, dtype=torch.float16) if value_np is not None else None
    else:
        pt_query = torch.tensor(query_np, dtype=torch.bfloat16) if query_np is not None else None
        pt_key = torch.tensor(key_np, dtype=torch.bfloat16) if key_np is not None else None
        pt_value = torch.tensor(value_np, dtype=torch.bfloat16) if value_np is not None else None

    pt_topk_mask = torch.tensor(topk_mask_np, dtype=torch.uint8) if topk_mask_np is not None else None
    pt_atten_mask = torch.tensor(atten_mask_np, dtype=torch.uint8) if atten_mask_np is not None else None

    return pt_query, pt_key, pt_value, pt_topk_mask, pt_atten_mask


def compare_output_accuracy(torch_npu_out, mindspore_out, output_name, dtype=torch.float16):
    """
    Compare accuracy between two outputs

    Args:
        torch_npu_out: torch_npu output (benchmark)
        mindspore_out: MindSpore output
        output_name: output name for printing information
        dtype: data type
    """
    # Convert to numpy arrays for comparison
    # For bfloat16 type, need to convert to float32 first because numpy doesn't support bfloat16
    if isinstance(torch_npu_out, torch.Tensor):
        if torch_npu_out.dtype == torch.bfloat16:
            torch_npu_np = torch_npu_out.float().cpu().numpy()
        else:
            torch_npu_np = torch_npu_out.cpu().numpy()
    else:
        torch_npu_np = np.array(torch_npu_out)

    if isinstance(mindspore_out, ms.Tensor):
        # MindSpore Tensor needs to be converted to numpy
        if mindspore_out.dtype == ms.bfloat16:
            mindspore_np = mindspore_out.float().asnumpy()
        else:
            mindspore_np = mindspore_out.asnumpy()
    else:
        mindspore_np = np.array(mindspore_out)

    # Check shape consistency
    if torch_npu_np.shape != mindspore_np.shape:
        error_msg = (f"{output_name} shape mismatch: torch_npu={torch_npu_np.shape}, "
                     f"mindspore={mindspore_np.shape}")
        print(f"ERROR: {error_msg}")
        assert False, error_msg

    # Check dtype consistency (for index types, check original dtype)
    if output_name == "topk_indices_out":
        # topk_indices should be int32 type, need to check original tensor dtype
        torch_orig_dtype = (torch_npu_out.dtype if isinstance(torch_npu_out, torch.Tensor)
                           else None)
        ms_orig_dtype = (mindspore_out.dtype if isinstance(mindspore_out, ms.Tensor)
                        else None)
        if torch_orig_dtype is not None and ms_orig_dtype is not None:
            # int32 and int64 can both be valid index types, but should be consistent
            torch_is_int = torch_orig_dtype in [torch.int32, torch.int64]
            ms_is_int = ms_orig_dtype in [ms.int32, ms.int64]
            if torch_is_int and ms_is_int:
                # Check if both are int32 or both are int64
                torch_is_int32 = torch_orig_dtype == torch.int32
                ms_is_int32 = ms_orig_dtype == ms.int32
                if torch_is_int32 != ms_is_int32:
                    error_msg = (f"{output_name} dtype mismatch: "
                               f"torch_npu={torch_orig_dtype}, "
                               f"mindspore={ms_orig_dtype}")
                    print(f"ERROR: {error_msg}")
                    assert False, error_msg
    else:
        # For float types, check dtype after converting to numpy (allow float32 comparison)
        if torch_npu_np.dtype != mindspore_np.dtype:
            # Allow comparison between float32 and float64 (both are float types)
            torch_is_float = np.issubdtype(torch_npu_np.dtype, np.floating)
            ms_is_float = np.issubdtype(mindspore_np.dtype, np.floating)
            if not (torch_is_float and ms_is_float):
                error_msg = (f"{output_name} dtype mismatch: "
                           f"torch_npu={torch_npu_np.dtype}, "
                           f"mindspore={mindspore_np.dtype}")
                print(f"ERROR: {error_msg}")
                assert False, error_msg

    # Convert to float32 for accuracy comparison
    torch_npu_fp32 = torch_npu_np.astype(np.float32)
    mindspore_fp32 = mindspore_np.astype(np.float32)

    # Calculate difference
    diff = np.abs(torch_npu_fp32 - mindspore_fp32)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)

    # Calculate relative error
    abs_torch_npu = np.abs(torch_npu_fp32)
    # Avoid division by zero
    abs_torch_npu = np.maximum(abs_torch_npu, 1e-8)
    relative_diff = diff / abs_torch_npu
    max_relative_diff = np.max(relative_diff)
    mean_relative_diff = np.mean(relative_diff)

    # Calculate accuracy statistics
    total_elements = torch_npu_np.size

    # Calculate pass rate under different accuracy thresholds
    # 1/1000 accuracy: relative error less than 0.001 or absolute error less than threshold
    threshold_1_1000 = np.maximum(np.abs(torch_npu_fp32) * 0.001, 1e-5)
    pass_1_1000 = np.sum(diff <= threshold_1_1000) / total_elements

    # 5/1000 accuracy: relative error less than 0.005 or absolute error less than threshold
    threshold_5_1000 = np.maximum(np.abs(torch_npu_fp32) * 0.005, 5e-5)
    pass_5_1000 = np.sum(diff <= threshold_5_1000) / total_elements

    # Print accuracy comparison information
    print(f"\n========== {output_name} accuracy comparison results ==========")
    print(f"Shape: torch_npu={torch_npu_np.shape}, mindspore={mindspore_np.shape}")
    print(f"Data type: torch_npu={torch_npu_np.dtype}, mindspore={mindspore_np.dtype}")
    print(f"Max absolute error: {max_diff:.6e}")
    print(f"Mean absolute error: {mean_diff:.6e}")
    print(f"Max relative error: {max_relative_diff:.6e}")
    print(f"Mean relative error: {mean_relative_diff:.6e}")
    print(f"1/1000 accuracy pass rate: {pass_1_1000*100:.2f}%")
    print(f"5/1000 accuracy pass rate: {pass_5_1000*100:.2f}%")

    # For index type outputs, use exact match
    if output_name == "topk_indices_out":
        # topk_indices should be int32 type, need exact match
        exact_match = np.array_equal(torch_npu_np, mindspore_np)
        print(f"Exact match: {exact_match}")
        if not exact_match:
            mismatch_count = np.sum(torch_npu_np != mindspore_np)
            print(f"Mismatch element count: {mismatch_count}/{total_elements}")
            print(f"Mismatch ratio: {mismatch_count/total_elements*100:.2f}%")
        print("=" * 50)
        return exact_match

    # For float type outputs, use relative error judgment
    # Select appropriate accuracy threshold based on data type
    if dtype == torch.bfloat16:
        # bfloat16 accuracy threshold
        if total_elements < 2048:
            error_threshold = 2**(-7)
        else:
            error_threshold = 2**(-6)
    else:
        # float16 accuracy threshold
        if total_elements < 2048:
            error_threshold = 2**(-8)
        else:
            error_threshold = 2**(-7)

    error_threshold_tensor = np.maximum(np.abs(torch_npu_fp32), 1) * error_threshold
    accuracy_pass = np.all(diff <= error_threshold_tensor)

    print(f"Accuracy standard pass: {accuracy_pass}")
    print("=" * 50)

    return accuracy_pass


def compare_results(torch_out, ms_out, dtype='fp16'):
    """Compare results between torch_npu and MindSpore"""
    if not _env_has_torch_npu:
        # CPU scenario: use single_golden_compare for accuracy verification
        for idx, (golden_t, actual_t) in enumerate(zip(torch_out, ms_out)):
            ksize = int(actual_t.shape[-1]) if actual_t.shape else 1
            assert test_utils.single_golden_compare(golden_t, actual_t, ksize), \
                f"Output {idx} mismatch in CPU comparison"
        return

    print(f"comparing mindspore with torch npu forward results...")

    # Determine torch dtype
    torch_dtype = torch.float16 if dtype == 'fp16' else torch.bfloat16

    # Output name list
    output_names = ["attention_out", "topk_indices_out", "softmax_max_out", "softmax_sum_out"]

    # Compare all 4 outputs
    assert len(ms_out) == len(torch_out), f"Output count mismatch: {len(ms_out)} vs {len(torch_out)}"

    all_pass = True
    for idx, (output_name, torch_output, ms_output) in enumerate(zip(output_names, torch_out, ms_out)):
        pass_result = compare_output_accuracy(torch_output, ms_output, output_name, dtype=torch_dtype)
        if not pass_result:
            all_pass = False

    assert all_pass, "Some outputs failed accuracy comparison"
    print("\nAll output accuracy comparisons passed!")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'kbk'])
def test_ops_nsa_compress_attention_torch_npu_scenario(mode):
    """
    Feature: nsa_compress_attention operator forward accuracy comparison
    Description: Compare MindSpore nsa_compress_attention forward results with torch_npu
                 Strictly following torch_npu test case scenario
    Expectation: Outputs match exactly between MindSpore and torch_npu
    """
    if not _env_has_torch_npu:
        pytest.skip("torch_npu not available, skip this test")

    set_context_mode(mode)

    # Strictly following torch_npu test case scenario
    # Test case parameters from torch_npu test_npu_nsa_compress_attention
    np.random.seed(42)
    query = np.random.randn(2633, 7, 8).astype(np.float16)
    key = np.random.randn(4072, 7, 8).astype(np.float16)
    value = np.random.randn(4072, 7, 7).astype(np.float16)
    scale_value = 0.3
    head_num = 7
    compress_block_size = 32
    compress_stride = 16
    select_block_size = 64
    select_block_count = 16

    # Generate masks strictly following torch_npu test case
    # Both torch_npu and MindSpore use uint8 type for masks (strictly following torch_npu test case)
    topk_mask_np = get_top_k_mask(1384, 567)
    atten_mask_np = np.triu(np.ones([1384, 2266]), k=1).astype(np.uint8)

    # Actual sequence lengths (prefix sum format)
    actual_seq_qlen = [1384, 2633]
    actual_cmp_seq_kvlen = [2266, 4072]
    actual_sel_seq_kvlen = [567, 1019]

    # Convert to tensors - strictly following torch_npu test case
    # All inputs use the same data types as torch_npu test case
    pt_query = torch.tensor(query, dtype=torch.float16)
    pt_key = torch.tensor(key, dtype=torch.float16)
    pt_value = torch.tensor(value, dtype=torch.float16)
    pt_topk_mask = torch.tensor(topk_mask_np, dtype=torch.uint8) if topk_mask_np is not None else None
    pt_atten_mask = torch.tensor(atten_mask_np, dtype=torch.uint8) if atten_mask_np is not None else None

    # MindSpore uses the same data types as torch_npu (strictly following torch_npu test case)
    ms_query = ms.Tensor(query, dtype=ms.float16)
    ms_key = ms.Tensor(key, dtype=ms.float16)
    ms_value = ms.Tensor(value, dtype=ms.float16)
    ms_topk_mask = ms.Tensor(topk_mask_np, dtype=ms.uint8) if topk_mask_np is not None else None
    ms_atten_mask = ms.Tensor(atten_mask_np, dtype=ms.uint8) if atten_mask_np is not None else None

    # torch_npu forward
    torch_out = torch_npu_nsa_compress_attention_forward(
        pt_query, pt_key, pt_value, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=pt_topk_mask, atten_mask=pt_atten_mask,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # MindSpore forward
    ms_out = nsa_compress_attention_forward_func(
        ms_query, ms_key, ms_value, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=ms_topk_mask, atten_mask=ms_atten_mask,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # Compare results
    compare_results(torch_out, ms_out, dtype='fp16')

