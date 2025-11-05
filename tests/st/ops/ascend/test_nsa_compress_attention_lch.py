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


def get_qkv(T1, T2, N1, N2, D1, D2, dtype=np.float32):
    """Generate random query, key, value tensors"""
    np.random.seed(42)
    query_np = np.random.randn(T1, N1, D1).astype(dtype)
    key_np = np.random.randn(T2, N2, D1).astype(dtype)
    value_np = np.random.randn(T2, N2, D2).astype(dtype)
    return query_np, key_np, value_np


def get_topk_mask(S1, S2):
    """Generate topk mask tensor"""
    topk_mask = np.eye(S1, S2, dtype=np.bool_)
    topk_mask[:, 0] = True  # 首列默认选择
    return topk_mask


def get_atten_mask(S1, S2):
    """Generate attention mask tensor (lower triangular)"""
    atten_mask = np.triu(np.ones((S1, S2), dtype=np.bool_), k=1)
    return atten_mask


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

    ms_topk_mask = ms.Tensor(topk_mask_np, dtype=ms.bool_) if topk_mask_np is not None else None
    ms_atten_mask = ms.Tensor(atten_mask_np, dtype=ms.bool_) if atten_mask_np is not None else None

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

    pt_topk_mask = torch.tensor(topk_mask_np, dtype=torch.bool) if topk_mask_np is not None else None
    pt_atten_mask = torch.tensor(atten_mask_np, dtype=torch.bool) if atten_mask_np is not None else None

    return pt_query, pt_key, pt_value, pt_topk_mask, pt_atten_mask


def compare_output_accuracy(torch_npu_out, mindspore_out, output_name, dtype=torch.float16):
    """
    对比两个输出的精度

    Args:
        torch_npu_out: torch_npu的输出（标杆）
        mindspore_out: MindSpore的输出
        output_name: 输出名称，用于打印信息
        dtype: 数据类型
    """
    # 转换为numpy数组进行对比
    # 对于bfloat16类型，需要先转换为float32，因为numpy不支持bfloat16
    if isinstance(torch_npu_out, torch.Tensor):
        if torch_npu_out.dtype == torch.bfloat16:
            torch_npu_np = torch_npu_out.float().cpu().numpy()
        else:
            torch_npu_np = torch_npu_out.cpu().numpy()
    else:
        torch_npu_np = np.array(torch_npu_out)

    if isinstance(mindspore_out, ms.Tensor):
        # MindSpore Tensor需要转换为numpy
        if mindspore_out.dtype == ms.bfloat16:
            mindspore_np = mindspore_out.float().asnumpy()
        else:
            mindspore_np = mindspore_out.asnumpy()
    else:
        mindspore_np = np.array(mindspore_out)

    # 检查shape一致性
    if torch_npu_np.shape != mindspore_np.shape:
        error_msg = (f"{output_name} shape mismatch: torch_npu={torch_npu_np.shape}, "
                     f"mindspore={mindspore_np.shape}")
        print(f"ERROR: {error_msg}")
        assert False, error_msg

    # 检查dtype一致性（对于索引类型，需要检查原始dtype）
    if output_name == "topk_indices_out":
        # topk_indices应该是int32类型，需要检查原始tensor的dtype
        torch_orig_dtype = (torch_npu_out.dtype if isinstance(torch_npu_out, torch.Tensor)
                           else None)
        ms_orig_dtype = (mindspore_out.dtype if isinstance(mindspore_out, ms.Tensor)
                        else None)
        if torch_orig_dtype is not None and ms_orig_dtype is not None:
            # int32和int64都可能是有效的索引类型，但应该一致
            torch_is_int = torch_orig_dtype in [torch.int32, torch.int64]
            ms_is_int = ms_orig_dtype in [ms.int32, ms.int64]
            if torch_is_int and ms_is_int:
                # 检查是否都是int32或都是int64
                torch_is_int32 = torch_orig_dtype == torch.int32
                ms_is_int32 = ms_orig_dtype == ms.int32
                if torch_is_int32 != ms_is_int32:
                    error_msg = (f"{output_name} dtype mismatch: "
                               f"torch_npu={torch_orig_dtype}, "
                               f"mindspore={ms_orig_dtype}")
                    print(f"ERROR: {error_msg}")
                    assert False, error_msg
    else:
        # 对于浮点类型，转换为numpy后检查dtype（允许float32的比较）
        if torch_npu_np.dtype != mindspore_np.dtype:
            # 允许float32和float64之间的比较（都是浮点类型）
            torch_is_float = np.issubdtype(torch_npu_np.dtype, np.floating)
            ms_is_float = np.issubdtype(mindspore_np.dtype, np.floating)
            if not (torch_is_float and ms_is_float):
                error_msg = (f"{output_name} dtype mismatch: "
                           f"torch_npu={torch_npu_np.dtype}, "
                           f"mindspore={mindspore_np.dtype}")
                print(f"ERROR: {error_msg}")
                assert False, error_msg

    # 转换为float32进行精度对比
    torch_npu_fp32 = torch_npu_np.astype(np.float32)
    mindspore_fp32 = mindspore_np.astype(np.float32)

    # 计算差异
    diff = np.abs(torch_npu_fp32 - mindspore_fp32)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)

    # 计算相对误差
    abs_torch_npu = np.abs(torch_npu_fp32)
    # 避免除零
    abs_torch_npu = np.maximum(abs_torch_npu, 1e-8)
    relative_diff = diff / abs_torch_npu
    max_relative_diff = np.max(relative_diff)
    mean_relative_diff = np.mean(relative_diff)

    # 计算精度统计
    total_elements = torch_npu_np.size

    # 计算不同精度阈值下的通过率
    # 1/1000精度：相对误差小于0.001或绝对误差小于阈值
    threshold_1_1000 = np.maximum(np.abs(torch_npu_fp32) * 0.001, 1e-5)
    pass_1_1000 = np.sum(diff <= threshold_1_1000) / total_elements

    # 5/1000精度：相对误差小于0.005或绝对误差小于阈值
    threshold_5_1000 = np.maximum(np.abs(torch_npu_fp32) * 0.005, 5e-5)
    pass_5_1000 = np.sum(diff <= threshold_5_1000) / total_elements

    # 打印精度对比信息
    print(f"\n========== {output_name} 精度对比结果 ==========")
    print(f"形状: torch_npu={torch_npu_np.shape}, mindspore={mindspore_np.shape}")
    print(f"数据类型: torch_npu={torch_npu_np.dtype}, mindspore={mindspore_np.dtype}")
    print(f"最大绝对误差: {max_diff:.6e}")
    print(f"平均绝对误差: {mean_diff:.6e}")
    print(f"最大相对误差: {max_relative_diff:.6e}")
    print(f"平均相对误差: {mean_relative_diff:.6e}")
    print(f"1/1000精度通过率: {pass_1_1000*100:.2f}%")
    print(f"5/1000精度通过率: {pass_5_1000*100:.2f}%")

    # 对于索引类型的输出，使用精确匹配
    if output_name == "topk_indices_out":
        # topk_indices应该是int32类型，需要精确匹配
        exact_match = np.array_equal(torch_npu_np, mindspore_np)
        print(f"精确匹配: {exact_match}")
        if not exact_match:
            mismatch_count = np.sum(torch_npu_np != mindspore_np)
            print(f"不匹配元素数量: {mismatch_count}/{total_elements}")
            print(f"不匹配比例: {mismatch_count/total_elements*100:.2f}%")
        print("=" * 50)
        return exact_match

    # 对于浮点类型的输出，使用相对误差判断
    # 根据数据类型选择合适的精度阈值
    if dtype == torch.bfloat16:
        # bfloat16精度阈值
        if total_elements < 2048:
            error_threshold = 2**(-7)
        else:
            error_threshold = 2**(-6)
    else:
        # float16精度阈值
        if total_elements < 2048:
            error_threshold = 2**(-8)
        else:
            error_threshold = 2**(-7)

    error_threshold_tensor = np.maximum(np.abs(torch_npu_fp32), 1) * error_threshold
    accuracy_pass = np.all(diff <= error_threshold_tensor)

    print(f"精度标准通过: {accuracy_pass}")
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

    # 确定torch dtype
    torch_dtype = torch.float16 if dtype == 'fp16' else torch.bfloat16

    # 输出名称列表
    output_names = ["attention_out", "topk_indices_out", "softmax_max_out", "softmax_sum_out"]

    # 比较所有4个输出
    assert len(ms_out) == len(torch_out), f"Output count mismatch: {len(ms_out)} vs {len(torch_out)}"

    all_pass = True
    for idx, (output_name, torch_output, ms_output) in enumerate(zip(output_names, torch_out, ms_out)):
        pass_result = compare_output_accuracy(torch_output, ms_output, output_name, dtype=torch_dtype)
        if not pass_result:
            all_pass = False

    assert all_pass, "Some outputs failed accuracy comparison"
    print("\n所有输出精度对比通过！")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'kbk'])
@pytest.mark.parametrize('dtype', ['fp16', 'bf16'])
def test_ops_nsa_compress_attention_normal(mode, dtype):
    """
    Feature: nsa_compress_attention operator forward accuracy comparison
    Description: Compare MindSpore nsa_compress_attention forward results with torch_npu
    Expectation: Outputs match exactly between MindSpore and torch_npu
    """
    if not _env_has_torch_npu:
        pytest.skip("torch_npu not available, skip this test")

    set_context_mode(mode)

    # Test case based on torch_npu test case
    T1, T2 = 2633, 4072
    N1, N2 = 7, 7
    D1, D2 = 8, 7

    query_np, key_np, value_np = get_qkv(T1, T2, N1, N2, D1, D2)

    scale_value = 0.3
    head_num = 7
    compress_block_size = 32
    compress_stride = 16
    select_block_size = 64
    select_block_count = 16

    # Generate masks
    # According to interface doc, mask shape should be [maxS1, maxS2] where maxS1 and maxS2 are max values
    # maxS1 = max query length = 2633, maxCmpS2 = max compressed kv length = 4072
    # maxSelS2 = max selected kv length = 1019
    topk_mask_np = get_topk_mask(2633, 1019)
    atten_mask_np = get_atten_mask(2633, 4072)

    # Actual sequence lengths (prefix sum)
    actual_seq_qlen = [1384, 2633]
    actual_cmp_seq_kvlen = [2266, 4072]
    actual_sel_seq_kvlen = [567, 1019]

    # Convert to tensors
    pt_query, pt_key, pt_value, pt_topk_mask, pt_atten_mask = get_torch_tensors(
        query_np, key_np, value_np, topk_mask_np, atten_mask_np, dtype)
    ms_query, ms_key, ms_value, ms_topk_mask, ms_atten_mask = get_ms_tensors(
        query_np, key_np, value_np, topk_mask_np, atten_mask_np, dtype)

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
    compare_results(torch_out, ms_out, dtype=dtype)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'kbk'])
@pytest.mark.parametrize('dtype', ['fp16'])
def test_ops_nsa_compress_attention_no_mask(mode, dtype):
    """
    Feature: nsa_compress_attention operator forward accuracy comparison without masks
    Description: Compare MindSpore nsa_compress_attention forward results with torch_npu (no masks)
    Expectation: Outputs match exactly between MindSpore and torch_npu
    """
    if not _env_has_torch_npu:
        pytest.skip("torch_npu not available, skip this test")

    set_context_mode(mode)

    # Simple test case
    T1, T2 = 256, 256
    N1, N2 = 8, 8
    D1, D2 = 128, 128

    query_np, key_np, value_np = get_qkv(T1, T2, N1, N2, D1, D2)

    scale_value = 1.0 / (D1 ** 0.5)
    head_num = 8
    compress_block_size = 32
    compress_stride = 16
    select_block_size = 64
    select_block_count = 16

    # Actual sequence lengths (prefix sum)
    actual_seq_qlen = [256]
    actual_cmp_seq_kvlen = [256]
    actual_sel_seq_kvlen = [256]

    # Convert to tensors (no masks)
    pt_query, pt_key, pt_value, _, _ = get_torch_tensors(
        query_np, key_np, value_np, None, None, dtype)
    ms_query, ms_key, ms_value, _, _ = get_ms_tensors(
        query_np, key_np, value_np, None, None, dtype)

    # torch_npu forward
    torch_out = torch_npu_nsa_compress_attention_forward(
        pt_query, pt_key, pt_value, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=None, atten_mask=None,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # MindSpore forward
    ms_out = nsa_compress_attention_forward_func(
        ms_query, ms_key, ms_value, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=None, atten_mask=None,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # Compare results
    compare_results(torch_out, ms_out, dtype=dtype)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'kbk'])
@pytest.mark.parametrize('dtype', ['fp16', 'bf16'])
def test_ops_nsa_compress_attention_batch(mode, dtype):
    """
    Feature: nsa_compress_attention operator forward accuracy comparison with batch processing
    Description: Compare MindSpore nsa_compress_attention forward results with torch_npu (batch case)
    Expectation: Outputs match exactly between MindSpore and torch_npu
    """
    if not _env_has_torch_npu:
        pytest.skip("torch_npu not available, skip this test")

    set_context_mode(mode)

    # Batch test case
    T1, T2 = 1024, 2048
    N1, N2 = 32, 16  # N1 = 2 * N2 (G=2)
    D1, D2 = 192, 128

    query_np, key_np, value_np = get_qkv(T1, T2, N1, N2, D1, D2)

    scale_value = 1.0 / (D1 ** 0.5)
    head_num = N1
    compress_block_size = 32
    compress_stride = 16
    select_block_size = 64
    select_block_count = 16

    # Actual sequence lengths (prefix sum) for batch processing
    actual_seq_qlen = [512, 1024]
    actual_cmp_seq_kvlen = [1024, 2048]
    actual_sel_seq_kvlen = [256, 512]

    # Convert to tensors
    pt_query, pt_key, pt_value, _, _ = get_torch_tensors(
        query_np, key_np, value_np, None, None, dtype)
    ms_query, ms_key, ms_value, _, _ = get_ms_tensors(
        query_np, key_np, value_np, None, None, dtype)

    # torch_npu forward
    torch_out = torch_npu_nsa_compress_attention_forward(
        pt_query, pt_key, pt_value, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=None, atten_mask=None,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # MindSpore forward
    ms_out = nsa_compress_attention_forward_func(
        ms_query, ms_key, ms_value, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=None, atten_mask=None,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # Compare results
    compare_results(torch_out, ms_out, dtype=dtype)

