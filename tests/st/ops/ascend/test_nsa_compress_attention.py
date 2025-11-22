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
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, ops
import mindspore.context as context
from tests.mark_utils import arg_mark
from tests.st.utils.test_utils import single_golden_compare
from tests.st.ops.test_tools.test_op import TEST_OP
from tests.st.pynative.utils import allclose_nparray
import torch

# PTA interface imports (if available)
try:
    import torch_npu
    PTA_AVAILABLE = True
except ImportError:
    PTA_AVAILABLE = False
    print("Warning: PTA interface not available, PTA comparison tests will be skipped")

# Simple control: Change this variable to control test mode
# Options: "cpu", "pta", "both"
TEST_MODE = "cpu"  # Change this to "cpu" or "pta" or "both"

# Simple Usage:
# 1. Change TEST_MODE above to control which tests to run:
#    - TEST_MODE = "cpu"   # Only CPU comparison tests
#    - TEST_MODE = "pta"   # Only PTA comparison tests  
#    - TEST_MODE = "both"  # Both CPU and PTA tests (default)
# 2. Run: pytest test_nsa_compress_attention.py
#
# Examples:
# - To run only CPU tests: Change TEST_MODE = "cpu", then run pytest
# - To run only PTA tests: Change TEST_MODE = "pta", then run pytest
# - To run both: Change TEST_MODE = "both", then run pytest

# PTA Interface Requirements:
# - compress_block_size: 32 (currently only supported value)
# - compress_stride: 16 (currently only supported value)
# - select_block_size: 64 (currently only supported value)
# - select_block_count: 16 (currently only supported value)
# - D must be multiple of 16
# - cmp_skv[i] <= 14000
# - All parameters must be 16-aligned
# - Head dimensions must satisfy: qD == kD && kD >= vD
# - Head counts must satisfy: qN >= kN && qN % kN == 0


def nsa_compress_attention_forward_func(query, key, value, scale_value, head_num, compress_block_size, 
                                        compress_stride, select_block_size, select_block_count, 
                                        topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                        actual_sel_seq_kvlen):
    """Forward function for nsa_compress_attention."""
    return ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                     compress_stride, select_block_size, select_block_count, 
                                     topk_mask=topk_mask, atten_mask=atten_mask, actual_seq_qlen=actual_seq_qlen,
                                     actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
                                     actual_sel_seq_kvlen=actual_sel_seq_kvlen)


def nsa_compress_attention_backward_func(query, key, value, scale_value, head_num, compress_block_size, 
                                        compress_stride, select_block_size, select_block_count, 
                                        topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                        actual_sel_seq_kvlen):
    """Backward function for nsa_compress_attention."""
    return ms.grad(nsa_compress_attention_forward_func, (0, 1, 2))(
        query, key, value, scale_value, head_num, compress_block_size, 
        compress_stride, select_block_size, select_block_count, 
        topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
        actual_sel_seq_kvlen
    )


@ms.jit
def nsa_compress_attention_forward_func_jit(query, key, value, scale_value, head_num, compress_block_size, 
                                           compress_stride, select_block_size, select_block_count, 
                                           topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                           actual_sel_seq_kvlen):
    return ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                     compress_stride, select_block_size, select_block_count, 
                                     topk_mask=topk_mask, atten_mask=atten_mask, actual_seq_qlen=actual_seq_qlen,
                                     actual_cmp_seq_kvlen=actual_cmp_seq_kvlen, 
                                     actual_sel_seq_kvlen=actual_sel_seq_kvlen)


@ms.jit
def nsa_compress_attention_backward_func_jit(query, key, value, scale_value, head_num, compress_block_size, 
                                            compress_stride, select_block_size, select_block_count, 
                                            topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                            actual_sel_seq_kvlen):
    return ms.grad(nsa_compress_attention_forward_func_jit, (0, 1, 2))(
        query, key, value, scale_value, head_num, compress_block_size, 
        compress_stride, select_block_size, select_block_count, 
        topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
        actual_sel_seq_kvlen
    )


def _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np, 
                        scale_value, head_num, compress_block_size, compress_stride, select_block_size, 
                        select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen, 
                        dtype=ms.float16):
    """Run forward and backward in MindSpore with numpy inputs, return MindSpore Tensors."""
    context.set_context(mode=context_mode)
    query = Tensor(query_np, dtype=dtype)
    key = Tensor(key_np, dtype=dtype)
    value = Tensor(value_np, dtype=dtype)
    if topk_mask_np is not None:
        topk_mask = Tensor(topk_mask_np, dtype=ms.bool_)
    else:
        topk_mask = None
    if atten_mask_np is not None:
        atten_mask = Tensor(atten_mask_np, dtype=ms.bool_)
    else:
        atten_mask = None
    
    # Note: Sequence length parameters are passed as Python lists to the operator
    # The BPROP handles the conversion to tensors internally

    if context_mode == ms.GRAPH_MODE:
        attention_out, topk_indices_out, softmax_max_out, softmax_sum_out = \
            nsa_compress_attention_forward_func_jit(query, key, value, scale_value, head_num, 
                                                   compress_block_size, compress_stride, select_block_size, 
                                                   select_block_count, topk_mask, atten_mask, 
                                                   actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen)
        grad_query, grad_key, grad_value = \
            nsa_compress_attention_backward_func_jit(query, key, value, scale_value, head_num, 
                                                    compress_block_size, compress_stride, select_block_size, 
                                                    select_block_count, topk_mask, atten_mask, 
                                                    actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen)
    else:
        attention_out, topk_indices_out, softmax_max_out, softmax_sum_out = \
            nsa_compress_attention_forward_func(query, key, value, scale_value, head_num, 
                                               compress_block_size, compress_stride, select_block_size, 
                                               select_block_count, topk_mask, atten_mask, 
                                               actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen)
        grad_query, grad_key, grad_value = \
            nsa_compress_attention_backward_func(query, key, value, scale_value, head_num, 
                                                compress_block_size, compress_stride, select_block_size, 
                                                select_block_count, topk_mask, atten_mask, 
                                                actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen)
    
    f_out = (attention_out.asnumpy(), topk_indices_out.asnumpy(), softmax_max_out.asnumpy(), softmax_sum_out.asnumpy())
    b_out = (grad_query.asnumpy(), grad_key.asnumpy(), grad_value.asnumpy())
    return f_out, b_out


def _pta_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                          head_num, compress_block_size, compress_stride, select_block_size, 
                          select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                          actual_sel_seq_kvlen, dtype=torch.float16):
    """PTA interface forward and backward pass for nsa_compress_attention."""
    if not PTA_AVAILABLE:
        raise RuntimeError("PTA interface not available")
    
    query = torch.from_numpy(query_np).to(dtype).npu()
    key = torch.from_numpy(key_np).to(dtype).npu()
    value = torch.from_numpy(value_np).to(dtype).npu()
    if topk_mask_np is not None:
        topk_mask = torch.from_numpy(topk_mask_np).to(torch.bool).npu()
    else:
        topk_mask = None
    if atten_mask_np is not None:
        atten_mask = torch.from_numpy(atten_mask_np).to(torch.bool).npu()
    else:
        atten_mask = None
    
    query.requires_grad_(True)
    key.requires_grad_(True)
    value.requires_grad_(True)
    
    # Call PTA interface with correct keyword arguments
    attention_out, topk_indices_out, softmax_max_out, softmax_sum_out = torch_npu.npu_nsa_compress_attention(
        query, key, value, scale_value, head_num, compress_block_size, compress_stride, 
        select_block_size, select_block_count, 
        topk_mask=topk_mask, 
        atten_mask=atten_mask, 
        actual_seq_qlen=actual_seq_qlen, 
        actual_cmp_seq_kvlen=actual_cmp_seq_kvlen, 
        actual_sel_seq_kvlen=actual_sel_seq_kvlen
    )
    
    # Compute gradients
    loss = attention_out.sum()
    loss.backward()

    f_out = (attention_out.cpu().detach().numpy(), topk_indices_out.cpu().detach().numpy(), softmax_max_out.cpu().detach().numpy(), softmax_sum_out.cpu().detach().numpy())
    b_out = (query.grad.cpu().detach().numpy(), key.grad.cpu().detach().numpy(), value.grad.cpu().detach().numpy())
    return f_out, b_out


def _torch_cpu_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                _head_num, _compress_block_size, _compress_stride, _select_block_size, 
                                select_block_count, _actual_seq_qlen, _actual_cmp_seq_kvlen, 
                                _actual_sel_seq_kvlen, dtype=torch.float32):
    """Simulate torch CPU forward and backward pass for nsa_compress_attention."""
    query = torch.from_numpy(query_np).to(dtype)
    key = torch.from_numpy(key_np).to(dtype)
    value = torch.from_numpy(value_np).to(dtype)
    
    query.requires_grad_(True)
    key.requires_grad_(True)
    value.requires_grad_(True)
    
    # Simulate attention computation
    T, N, D = query.shape
    scale_factor = scale_value / np.sqrt(D)
    
    # Compute attention scores
    scores = torch.matmul(query, key.transpose(-2, -1)) * scale_factor
    
    # Apply attention mask if provided
    if atten_mask_np is not None:
        atten_mask = torch.from_numpy(atten_mask_np).to(torch.bool)
        scores = scores.masked_fill(~atten_mask, float('-inf'))
    
    # Compute softmax
    softmax_out = torch.softmax(scores, dim=-1)
    softmax_max = torch.max(softmax_out, dim=-1, keepdim=True)[0]
    softmax_sum = torch.sum(softmax_out, dim=-1, keepdim=True)
    
    # Compute attention output
    attention_out = torch.matmul(softmax_out, value)
    
    # Simulate topk selection
    if topk_mask_np is not None:
        topk_mask = torch.from_numpy(topk_mask_np).to(torch.bool)
        # Apply topk mask to select topk indices
        topk_indices = torch.topk(scores, select_block_count, dim=-1)[1]
        topk_indices = topk_indices.masked_fill(~topk_mask, 0)
    else:
        topk_indices = torch.topk(scores, select_block_count, dim=-1)[1]
    
    # Convert to expected output shapes
    # softmax_max_out and softmax_sum_out should have shape (T, N, 8)
    softmax_max_out = softmax_max.expand(T, N, 8).to(torch.float32)
    softmax_sum_out = softmax_sum.expand(T, N, 8).to(torch.float32)
    # topk_indices_out should have shape (T, N, select_block_count)
    topk_indices_out = topk_indices.to(torch.int32)
    
    # Compute gradients
    loss = attention_out.sum()
    loss.backward()

    f_out = (attention_out.detach().numpy(), topk_indices_out.detach().numpy(),
            softmax_max_out.detach().numpy(), softmax_sum_out.detach().numpy())
    b_out = (query.grad.detach().numpy(), key.grad.detach().numpy(), value.grad.detach().numpy())
    return f_out, b_out


def _gen_inputs_for_compare(T, _N, D, head_num, _compress_block_size, _compress_stride, _select_block_size,
                            select_block_count, seed=2022, dtype=np.float16, use_masks=False):
    """Generate test inputs for nsa_compress_attention operator."""
    np.random.seed(seed)
    
    # Generate query, key, value tensors
    # PTA interface requires query, key, value to have the same head count
    query_np = np.random.randn(T, head_num, D).astype(dtype)
    key_np = np.random.randn(T, head_num, D).astype(dtype)
    value_np = np.random.randn(T, head_num, D).astype(dtype)
    
    # Generate masks (now required)
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, select_block_count]
    maxSq = T  # max query sequence length
    maxSkv = T  # max key/value sequence length  
    maxSelSkv = select_block_count  # max select sequence length (must match select_block_count)
    
    # Generate actual sequence lengths (prefix sum format as required by PTA)
    # For batch processing: each batch has different sequence lengths
    batch_sizes = [T // 4, T // 4, T // 2]  # [32, 32, 64] for T=128
    actual_seq_qlen = [batch_sizes[0], batch_sizes[0] + batch_sizes[1], batch_sizes[0] + batch_sizes[1] + batch_sizes[2]]
    actual_cmp_seq_kvlen = [batch_sizes[0], batch_sizes[0] + batch_sizes[1], batch_sizes[0] + batch_sizes[1] + batch_sizes[2]]
    actual_sel_seq_kvlen = [batch_sizes[0] // 2, batch_sizes[0] // 2 + batch_sizes[1] // 2, batch_sizes[0] // 2 + batch_sizes[1] // 2 + batch_sizes[2] // 2]
    
    # Generate masks with correct shapes
    if use_masks:
        topk_mask_np = np.random.choice([True, False], size=(maxSq, maxSelSkv), p=[0.7, 0.3]).astype(np.bool_)
        atten_mask_np = np.random.choice([True, False], size=(maxSq, maxSkv), p=[0.8, 0.2]).astype(np.bool_)
    else:
        # Generate default masks (all True)
        topk_mask_np = np.ones((maxSq, maxSelSkv), dtype=np.bool_)
        atten_mask_np = np.ones((maxSq, maxSkv), dtype=np.bool_)

    return (query_np, key_np, value_np, topk_mask_np, atten_mask_np, actual_seq_qlen, 
            actual_cmp_seq_kvlen, actual_sel_seq_kvlen)

def allclose_nparray_tuple(ms_out, expected_out, loss):
    for ms_out_item, expected_out_item in zip(ms_out, expected_out):
        allclose_nparray(ms_out_item, expected_out_item, loss, loss)


def get_top_k_mask(S1, S2):
    top_k_masks = np.eye(S1, S2)
    top_k_masks[:, 0] = 1  # 首列默认选择
    top_k_masks = top_k_masks.astype(np.bool_)
    return top_k_masks


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("comparison_mode", 
                         ["cpu"] if TEST_MODE == "cpu" else 
                         ["pta"] if TEST_MODE == "pta" else 
                         ["cpu", "pta"])
def test_nsa_compress_attention_base(context_mode, comparison_mode):
    """
    Feature: NSACompressAttention forward numerical accuracy
    Description: Compare MindSpore results with CPU golden (tolerance-based) or PTA interface (exact match)
    Expectation: CPU comparison meets tolerance standards, PTA comparison requires 100% consistency
    """
    # Skip PTA comparison if PTA interface not available
    if comparison_mode == "pta" and not PTA_AVAILABLE:
        pytest.skip("PTA interface not available, skipping PTA comparison test")
    
    # ACLNN接口建议：D必须是16的倍数，最大不超过256；N最大不超过128
    # 固定随机种子确保可复现性
    np.random.seed(42)
    
    # 根据ACLNN接口建议设置参数
    T_q, N, D = 2633, 7, 16  # D必须是16的倍数
    T_k = 4072
    query_np = np.random.randn(T_q, N, D).astype(np.float16)
    key_np = np.random.randn(T_k, N, D).astype(np.float16)
    value_np = np.random.randn(T_k, N, D).astype(np.float16)  # value的D维度应与query/key一致
    
    # 使用标准的scale_value: 1/sqrt(D)，符合ACLNN接口建议
    scale_value = 1.0 / (D ** 0.5)
    head_num = N
    
    # ACLNN接口约束：compress_block_size/compress_stride/select_block_size必须是16的倍数
    # compress_block_size >= compress_stride, select_block_size >= compress_block_size
    compress_block_size = 32  # 16的倍数，符合约束
    compress_stride = 16  # 16的倍数，且 compress_block_size >= compress_stride
    select_block_size = 64  # 16的倍数，且 select_block_size >= compress_block_size
    select_block_count = 16  # 正整数，符合约束

    # mask需要覆盖所有query和key，不能只覆盖第一个batch
    # topk_mask: (所有query长度, 所有selected kv长度) = (2633, 1019)
    # atten_mask: (所有query长度, 所有compressed kv长度) = (2633, 4072)
    topk_mask_np = get_top_k_mask(2633, 1019).astype(np.uint8)
    atten_mask_np = np.triu(np.ones([2633, 4072]), k=1).astype(np.uint8)
    actual_seq_qlen = [1384, 2633]
    actual_cmp_seq_kvlen = [2266, 4072]
    actual_sel_seq_kvlen = [567, 1019]

    ms_f_out, ms_b_out = _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np, 
                                     scale_value, head_num, compress_block_size, compress_stride, select_block_size, 
                                     select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen, 
                                     ms.float16)

    # Reference outputs based on comparison mode
    if comparison_mode == "pta":
        # PTA interface comparison (exact match required)
        expected_f_out, expected_b_out = _pta_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                           head_num, compress_block_size, compress_stride, select_block_size, 
                                           select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                           actual_sel_seq_kvlen, torch.float16)
        loss = 0
    else:
        # CPU comparison (tolerance-based)
        expected_f_out, expected_b_out = _torch_cpu_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                                 head_num, compress_block_size, compress_stride, select_block_size, 
                                                 select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                                 actual_sel_seq_kvlen, torch.float32)
        loss = 1e-3
    # Compare outputs using unified comparison function
    allclose_nparray_tuple(ms_f_out, expected_f_out, loss)
    allclose_nparray_tuple(ms_b_out, expected_b_out, loss)

@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("comparison_mode", 
                         ["cpu"] if TEST_MODE == "cpu" else 
                         ["pta"] if TEST_MODE == "pta" else 
                         ["cpu", "pta"])
def test_nsa_compress_attention_cv_metric_against_torch_cpu(context_mode, comparison_mode):
    """
    Feature: NSACompressAttention forward numerical accuracy
    Description: Compare MindSpore results with CPU golden (tolerance-based) or PTA interface (exact match)
    Expectation: CPU comparison meets tolerance standards, PTA comparison requires 100% consistency
    """
    # Skip PTA comparison if PTA interface not available
    if comparison_mode == "pta" and not PTA_AVAILABLE:
        pytest.skip("PTA interface not available, skipping PTA comparison test")
    
    # Generate inputs - conforming to PTA interface requirements
    T, N, D = 128, 8, 64
    head_num = N  # head_num should match query's head count
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)

    (query_np, key_np, value_np, topk_mask_np, atten_mask_np, actual_seq_qlen,
     actual_cmp_seq_kvlen, actual_sel_seq_kvlen) = \
        _gen_inputs_for_compare(T, N, D, head_num, compress_block_size, compress_stride, select_block_size,
                                select_block_count, seed=2022, dtype=np.float16, use_masks=False)

    # MindSpore outputs (float16)
    ms_f_out, ms_b_out = _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np, 
                                     scale_value, head_num, compress_block_size, compress_stride, select_block_size, 
                                     select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen, 
                                     ms.float16)

    # Reference outputs based on comparison mode
    if comparison_mode == "pta":
        # PTA interface comparison (exact match required)
        expected_f_out, expected_b_out = _pta_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                           head_num, compress_block_size, compress_stride, select_block_size, 
                                           select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                           actual_sel_seq_kvlen, torch.float16)
        loss = 0
    else:
        # CPU comparison (tolerance-based)
        expected_f_out, expected_b_out = _torch_cpu_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                                 head_num, compress_block_size, compress_stride, select_block_size, 
                                                 select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                                 actual_sel_seq_kvlen, torch.float32)
        loss = 1e-3
    # Compare outputs using unified comparison function
    allclose_nparray_tuple(ms_f_out, expected_f_out, loss)
    allclose_nparray_tuple(ms_b_out, expected_b_out, loss)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("comparison_mode", 
                         ["cpu"] if TEST_MODE == "cpu" else 
                         ["pta"] if TEST_MODE == "pta" else 
                         ["cpu", "pta"])
@pytest.mark.parametrize(
    "case_conf",
    [
        # basic valid - conforming to ACLNN interface requirements (D must be multiple of 16)
        {"T": 128, "N": 8, "D": 64, "head_num": 8, "compress_block_size": 32, "compress_stride": 16,
         "select_block_size": 64, "select_block_count": 8, "dtype": np.float16, 
         "seed": 1001, "use_masks": False},
        # with masks - smaller dimensions for mask testing (D must be multiple of 16)
        {"T": 64, "N": 4, "D": 32, "head_num": 4, "compress_block_size": 32, "compress_stride": 16,
         "select_block_size": 64, "select_block_count": 8, "dtype": np.float16, 
         "seed": 2027, "use_masks": True},
        # larger dimensions - but still within ACLNN constraints (D must be multiple of 16, max 256)
        {"T": 256, "N": 16, "D": 128, "head_num": 16, "compress_block_size": 32, "compress_stride": 16,
         "select_block_size": 64, "select_block_count": 8, "dtype": np.float16, 
         "seed": 2, "use_masks": False},
        # bf16 path - conforming to ACLNN requirements (D must be multiple of 16)
        {"T": 64, "N": 4, "D": 32, "head_num": 4, "compress_block_size": 32, "compress_stride": 16,
         "select_block_size": 64, "select_block_count": 8, "dtype": np.float32, 
         "seed": 22, "use_masks": False, "ms_dtype": ms.bfloat16},
    ],
)
def test_nsa_compress_attention_functional_general(context_mode, comparison_mode, case_conf):
    """
    Feature: Functional coverage across representative specs and data types
    Description: Run multiple configurations including bf16 and compare to CPU golden (tolerance-based) or PTA interface (exact match)
    Expectation: CPU comparison meets tolerance standards, PTA comparison requires 100% consistency
    """
    # Skip PTA comparison if PTA interface not available
    if comparison_mode == "pta" and not PTA_AVAILABLE:
        pytest.skip("PTA interface not available, skipping PTA comparison test")
    
    T = case_conf["T"]
    N = case_conf["N"]
    D = case_conf["D"]
    head_num = case_conf["head_num"]
    compress_block_size = case_conf["compress_block_size"]
    compress_stride = case_conf["compress_stride"]
    select_block_size = case_conf["select_block_size"]
    select_block_count = case_conf["select_block_count"]
    # ACLNN接口建议：使用标准的scale_value = 1/sqrt(D)
    scale_value = 1.0 / (D ** 0.5)
    dtype_np = case_conf.get("dtype", np.float16)
    seed = case_conf.get("seed", 0)
    use_masks = case_conf.get("use_masks", False)
    ms_dtype = case_conf.get("ms_dtype", ms.float16)

    (query_np, key_np, value_np, topk_mask_np, atten_mask_np, actual_seq_qlen, 
     actual_cmp_seq_kvlen, actual_sel_seq_kvlen) = \
        _gen_inputs_for_compare(T, N, D, head_num, compress_block_size, compress_stride, select_block_size,
                                select_block_count, seed=seed, dtype=dtype_np, use_masks=use_masks)

    if ms_dtype == ms.bfloat16:
        query_np = torch.from_numpy(query_np).to(torch.bfloat16).to(torch.float32).numpy()
        key_np = torch.from_numpy(key_np).to(torch.bfloat16).to(torch.float32).numpy()
        value_np = torch.from_numpy(value_np).to(torch.bfloat16).to(torch.float32).numpy()

    # MindSpore outputs
    ms_f_out, ms_b_out = _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np, 
                                     scale_value, head_num, compress_block_size, compress_stride, select_block_size, 
                                     select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen, 
                                     ms_dtype)

    # Reference outputs based on comparison mode
    if comparison_mode == "pta":
        # PTA interface comparison (exact match required)
        expected_f_out, expected_b_out = _pta_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                           head_num, compress_block_size, compress_stride, select_block_size, 
                                           select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                           actual_sel_seq_kvlen, torch.float16)
        loss = 0
    else:
        # CPU comparison (tolerance-based)
        expected_f_out, expected_b_out = _torch_cpu_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                                 head_num, compress_block_size, compress_stride, select_block_size, 
                                                 select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                                 actual_sel_seq_kvlen, torch.float32)
        loss = 1e-3
    # Compare outputs using unified comparison function
    allclose_nparray_tuple(ms_f_out, expected_f_out, loss)
    allclose_nparray_tuple(ms_b_out, expected_b_out, loss)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_with_masks(context_mode):
    """
    Feature: NSACompressAttention with attention and topk masks
    Description: Test forward pass with atten_mask and topk_mask parameters
    Expectation: Operator handles mask parameters correctly and matches golden
    """
    T, N, D = 64, 4, 32
    head_num = 4
    compress_block_size = 8
    compress_stride = 4
    select_block_size = 16
    select_block_count = 1
    scale_value = 1.0

    (query_np, key_np, value_np, topk_mask_np, atten_mask_np, actual_seq_qlen,
     actual_cmp_seq_kvlen, actual_sel_seq_kvlen) = \
        _gen_inputs_for_compare(T, N, D, head_num, compress_block_size, compress_stride, select_block_size,
                                select_block_count, seed=2022, dtype=np.float16, use_masks=True)

    # MindSpore outputs
    ms_f_out, ms_b_out = _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np, 
                             scale_value, head_num, compress_block_size, compress_stride, select_block_size, 
                             select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen, 
                             ms.float16)
    # Torch CPU baselines
    expected_f_out, expected_b_out = _torch_cpu_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                   head_num, compress_block_size, compress_stride, select_block_size, 
                                   select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                   actual_sel_seq_kvlen, torch.float32)
    # Compare outputs
    allclose_nparray_tuple(ms_f_out, expected_f_out, 1e-3)
    allclose_nparray_tuple(ms_b_out, expected_b_out, 1e-3)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("comparison_mode", 
                         ["cpu"] if TEST_MODE == "cpu" else 
                         ["pta"] if TEST_MODE == "pta" else 
                         ["cpu", "pta"])
def test_nsa_compress_attention_grad_numerical_accuracy(context_mode, comparison_mode):
    """
    Feature: NSACompressAttention backward numerical accuracy
    Description: Compare MindSpore gradients with CPU golden (tolerance-based) or PTA interface (exact match)
    Expectation: CPU comparison meets tolerance standards, PTA comparison requires 100% consistency
    """
    # Skip PTA comparison if PTA interface not available
    if comparison_mode == "pta" and not PTA_AVAILABLE:
        pytest.skip("PTA interface not available, skipping PTA comparison test")
    
    # Generate test data - conforming to PTA interface requirements
    T, N, D = 32, 2, 16
    head_num = 2
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [16, 24, 32]
    actual_cmp_seq_kvlen = [16, 24, 32]
    actual_sel_seq_kvlen = [8, 12, 16]

    (query_np, key_np, value_np, topk_mask_np, atten_mask_np, actual_seq_qlen,
     actual_cmp_seq_kvlen, actual_sel_seq_kvlen) = \
        _gen_inputs_for_compare(T, N, D, head_num, compress_block_size, compress_stride, select_block_size,
                                select_block_count, seed=2022, dtype=np.float16, use_masks=False)

    # MindSpore outputs (float16)
    ms_f_out, ms_b_out = _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np, 
                                     scale_value, head_num, compress_block_size, compress_stride, select_block_size, 
                                     select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen, 
                                     ms.float16)

    # Reference outputs based on comparison mode
    if comparison_mode == "pta":
        # PTA interface comparison (exact match required)
        expected_f_out, expected_b_out = _pta_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                           head_num, compress_block_size, compress_stride, select_block_size, 
                                           select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                           actual_sel_seq_kvlen, torch.float16)
        loss = 0
    else:
        # CPU comparison (tolerance-based)
        expected_f_out, expected_b_out = _torch_cpu_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                                 head_num, compress_block_size, compress_stride, select_block_size, 
                                                 select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                                 actual_sel_seq_kvlen, torch.float32)
        loss = 1e-3
    # Compare outputs using unified comparison function
    allclose_nparray_tuple(ms_f_out, expected_f_out, loss)
    allclose_nparray_tuple(ms_b_out, expected_b_out, loss)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("comparison_mode", 
                         ["cpu"] if TEST_MODE == "cpu" else 
                         ["pta"] if TEST_MODE == "pta" else 
                         ["cpu", "pta"])
def test_nsa_compress_attention_grad_with_masks(context_mode, comparison_mode):
    """
    Feature: NSACompressAttention backward with masks
    Description: Test backward gradient computation with attention and topk masks
    Expectation: CPU comparison meets tolerance standards, PTA comparison requires 100% consistency
    """
    # Skip PTA comparison if PTA interface not available
    if comparison_mode == "pta" and not PTA_AVAILABLE:
        pytest.skip("PTA interface not available, skipping PTA comparison test")
    
    T, N, D = 32, 2, 16
    head_num = 2
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [16, 24, 32]
    actual_cmp_seq_kvlen = [16, 24, 32]
    actual_sel_seq_kvlen = [8, 12, 16]

    (query_np, key_np, value_np, topk_mask_np, atten_mask_np, actual_seq_qlen,
     actual_cmp_seq_kvlen, actual_sel_seq_kvlen) = \
        _gen_inputs_for_compare(T, N, D, head_num, compress_block_size, compress_stride, select_block_size,
                                select_block_count, seed=2022, dtype=np.float16, use_masks=True)

    # MindSpore outputs
    ms_f_out, ms_b_out = _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np, 
                                     scale_value, head_num, compress_block_size, compress_stride, select_block_size, 
                                     select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen, 
                                     ms.float16)

    # Reference outputs based on comparison mode
    if comparison_mode == "pta":
        # PTA interface comparison (exact match required)
        expected_f_out, expected_b_out = _pta_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                           head_num, compress_block_size, compress_stride, select_block_size, 
                                           select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                           actual_sel_seq_kvlen, torch.float16)
        loss = 0
    else:
        # CPU comparison (tolerance-based)
        expected_f_out, expected_b_out = _torch_cpu_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                                 head_num, compress_block_size, compress_stride, select_block_size, 
                                                 select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                                 actual_sel_seq_kvlen, torch.float32)
        loss = 1e-3
    # Compare outputs using unified comparison function
    allclose_nparray_tuple(ms_f_out, expected_f_out, loss)
    allclose_nparray_tuple(ms_b_out, expected_b_out, loss)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_pta_constraints_validation(context_mode):
    """
    Feature: NSACompressAttention PTA constraints validation
    Description: Verify all test cases conform to PTA interface constraints
    Expectation: All parameters meet PTA interface requirements
    """
    if not PTA_AVAILABLE:
        pytest.skip("PTA interface not available, skipping PTA constraints validation test")
    
    # Test case conforming to PTA interface requirements
    T, N, D = 64, 4, 32
    head_num = 4
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [32, 48, 64]
    actual_cmp_seq_kvlen = [32, 48, 64]
    actual_sel_seq_kvlen = [16, 24, 32]

    (query_np, key_np, value_np, topk_mask_np, atten_mask_np, actual_seq_qlen,
     actual_cmp_seq_kvlen, actual_sel_seq_kvlen) = \
        _gen_inputs_for_compare(T, N, D, head_num, compress_block_size, compress_stride, select_block_size,
                                select_block_count, seed=2022, dtype=np.float16, use_masks=False)

    # Verify PTA constraints
    assert compress_block_size == 32, "PTA constraint: compress_block_size must be 32"
    assert compress_stride == 16, "PTA constraint: compress_stride must be 16"
    assert select_block_size == 64, "PTA constraint: select_block_size must be 64"
    assert select_block_count == 16, "PTA constraint: select_block_count must be 16"
    assert compress_block_size >= compress_stride, "PTA constraint: compress_block_size >= compress_stride"
    assert select_block_size >= compress_block_size, "PTA constraint: select_block_size >= compress_block_size"
    assert select_block_size % compress_stride == 0, "PTA constraint: select_block_size % compress_stride == 0"
    assert D % 16 == 0, "PTA constraint: D must be multiple of 16"
    assert max(actual_cmp_seq_kvlen) <= 14000, "PTA constraint: cmp_skv[i] <= 14000"

    # MindSpore outputs
    ms_f_out, ms_b_out = _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np, 
                                     scale_value, head_num, compress_block_size, compress_stride, select_block_size, 
                                     select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen, 
                                     ms.float16)

    # PTA interface outputs
    expected_f_out, expected_b_out = _pta_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                       head_num, compress_block_size, compress_stride, select_block_size, 
                                       select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                       actual_sel_seq_kvlen, torch.float16)
    loss = 0
    # Compare outputs with exact match requirement
    allclose_nparray_tuple(ms_f_out, expected_f_out, loss)
    allclose_nparray_tuple(ms_b_out, expected_b_out, loss)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_pta_exact_match(context_mode):
    """
    Feature: NSACompressAttention PTA exact match verification
    Description: Verify MindSpore implementation matches PTA interface exactly (100% consistency)
    Expectation: All outputs match PTA interface exactly with zero tolerance
    """
    if not PTA_AVAILABLE:
        pytest.skip("PTA interface not available, skipping PTA exact match test")
    
    # Generate test data - conforming to PTA interface requirements
    T, N, D = 64, 4, 32
    head_num = 4
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [32, 48, 64]
    actual_cmp_seq_kvlen = [32, 48, 64]
    actual_sel_seq_kvlen = [16, 24, 32]

    (query_np, key_np, value_np, topk_mask_np, atten_mask_np, actual_seq_qlen,
     actual_cmp_seq_kvlen, actual_sel_seq_kvlen) = \
        _gen_inputs_for_compare(T, N, D, head_num, compress_block_size, compress_stride, select_block_size,
                                select_block_count, seed=2022, dtype=np.float16, use_masks=False)

    # MindSpore outputs
    ms_f_out, ms_b_out = _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np, 
                                     scale_value, head_num, compress_block_size, compress_stride, select_block_size, 
                                     select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen, 
                                     ms.float16)
    # PTA interface outputs
    expected_f_out, expected_b_out = _pta_forward_backward(query_np, key_np, value_np, topk_mask_np, atten_mask_np, scale_value, 
                                       head_num, compress_block_size, compress_stride, select_block_size, 
                                       select_block_count, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                       actual_sel_seq_kvlen, torch.float16)
    loss = 0
    # Compare outputs with exact match requirement
    allclose_nparray_tuple(ms_f_out, expected_f_out, loss)
    allclose_nparray_tuple(ms_b_out, expected_b_out, loss)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_exception_invalid_head_num(context_mode):
    """
    Feature: Argument validation for head_num
    Description: head_num is 0 or negative
    Expectation: Raises ValueError/RuntimeError/TypeError
    """
    context.set_context(mode=context_mode)
    T, N, D = 64, 4, 32
    head_num = 0  # invalid
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [32, 48, 64]
    actual_cmp_seq_kvlen = [32, 48, 64]
    actual_sel_seq_kvlen = [16, 24, 32]

    rng = np.random.default_rng(100)
    query_np = rng.standard_normal((T, N, D)).astype(np.float16)
    key_np = rng.standard_normal((T, N, D)).astype(np.float16)
    value_np = rng.standard_normal((T, N, D)).astype(np.float16)

    query = Tensor(query_np, dtype=ms.float16)
    key = Tensor(key_np, dtype=ms.float16)
    value = Tensor(value_np, dtype=ms.float16)

    # Generate required masks - conforming to PTA requirements
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, maxSelSkv]
    maxSq = T  # max query sequence length
    maxSkv = T  # max key/value sequence length  
    maxSelSkv = T // 2  # max select sequence length
    atten_mask = Tensor(np.ones((maxSq, maxSkv), dtype=np.bool_))
    topk_mask = Tensor(np.ones((maxSq, maxSelSkv), dtype=np.bool_))
    
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        y = ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                      compress_stride, select_block_size, select_block_count, 
                                      topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                      actual_sel_seq_kvlen)
        y[0].asnumpy()


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_exception_invalid_compress_block_size(context_mode):
    """
    Feature: Parameter constraints for compress_block_size
    Description: Use compress_block_size not multiple of 16 or out of valid ranges
    Expectation: Raises ValueError/RuntimeError/TypeError
    """
    context.set_context(mode=context_mode)
    T, N, D = 64, 4, 32
    head_num = 4
    compress_block_size = 18  # not multiple of 16 - invalid for PTA
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [32, 48, 64]
    actual_cmp_seq_kvlen = [32, 48, 64]
    actual_sel_seq_kvlen = [16, 24, 32]

    rng = np.random.default_rng(101)
    query_np = rng.standard_normal((T, N, D)).astype(np.float16)
    key_np = rng.standard_normal((T, N, D)).astype(np.float16)
    value_np = rng.standard_normal((T, N, D)).astype(np.float16)

    query = Tensor(query_np, dtype=ms.float16)
    key = Tensor(key_np, dtype=ms.float16)
    value = Tensor(value_np, dtype=ms.float16)

    # Generate required masks - conforming to PTA requirements
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, maxSelSkv]
    maxSq = T  # max query sequence length
    maxSkv = T  # max key/value sequence length  
    maxSelSkv = T // 2  # max select sequence length
    atten_mask = Tensor(np.ones((maxSq, maxSkv), dtype=np.bool_))
    topk_mask = Tensor(np.ones((maxSq, maxSelSkv), dtype=np.bool_))
    
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        y = ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                      compress_stride, select_block_size, select_block_count, 
                                      topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                      actual_sel_seq_kvlen)
        y[0].asnumpy()


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_exception_stride_gt_block(context_mode):
    """
    Feature: Parameter constraint stride <= block
    Description: Set compress_stride greater than compress_block_size
    Expectation: Raises ValueError/RuntimeError/TypeError
    """
    context.set_context(mode=context_mode)
    T, N, D = 64, 4, 32
    head_num = 4
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 32      # stride > block - invalid for PTA
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [32, 48, 64]
    actual_cmp_seq_kvlen = [32, 48, 64]
    actual_sel_seq_kvlen = [16, 24, 32]

    rng = np.random.default_rng(102)
    query_np = rng.standard_normal((T, N, D)).astype(np.float16)
    key_np = rng.standard_normal((T, N, D)).astype(np.float16)
    value_np = rng.standard_normal((T, N, D)).astype(np.float16)

    query = Tensor(query_np, dtype=ms.float16)
    key = Tensor(key_np, dtype=ms.float16)
    value = Tensor(value_np, dtype=ms.float16)

    # Generate required masks - conforming to PTA requirements
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, maxSelSkv]
    maxSq = T  # max query sequence length
    maxSkv = T  # max key/value sequence length  
    maxSelSkv = T // 2  # max select sequence length
    atten_mask = Tensor(np.ones((maxSq, maxSkv), dtype=np.bool_))
    topk_mask = Tensor(np.ones((maxSq, maxSelSkv), dtype=np.bool_))
    
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        y = ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                      compress_stride, select_block_size, select_block_count, 
                                      topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                      actual_sel_seq_kvlen)
        y[0].asnumpy()


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_exception_d_not_multiple_16(context_mode):
    """
    Feature: Input channel alignment D % 16 == 0
    Description: Use D not divisible by 16
    Expectation: Raises ValueError/RuntimeError/TypeError
    """
    context.set_context(mode=context_mode)
    T, N, D = 64, 4, 18  # D not multiple of 16 - invalid for PTA
    head_num = 4
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [32, 48, 64]
    actual_cmp_seq_kvlen = [32, 48, 64]
    actual_sel_seq_kvlen = [16, 24, 32]

    rng = np.random.default_rng(103)
    query_np = rng.standard_normal((T, N, D)).astype(np.float16)
    key_np = rng.standard_normal((T, N, D)).astype(np.float16)
    value_np = rng.standard_normal((T, N, D)).astype(np.float16)

    query = Tensor(query_np, dtype=ms.float16)
    key = Tensor(key_np, dtype=ms.float16)
    value = Tensor(value_np, dtype=ms.float16)

    # Generate required masks - conforming to PTA requirements
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, maxSelSkv]
    maxSq = T  # max query sequence length
    maxSkv = T  # max key/value sequence length  
    maxSelSkv = T // 2  # max select sequence length
    atten_mask = Tensor(np.ones((maxSq, maxSkv), dtype=np.bool_))
    topk_mask = Tensor(np.ones((maxSq, maxSelSkv), dtype=np.bool_))
    
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        y = ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                      compress_stride, select_block_size, select_block_count, 
                                      topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                      actual_sel_seq_kvlen)
        y[0].asnumpy()


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_exception_dtype_mismatch(context_mode):
    """
    Feature: Dtype validation and consistency
    Description: query, key, value have different dtypes
    Expectation: Raises ValueError/RuntimeError/TypeError
    """
    context.set_context(mode=context_mode)
    T, N, D = 64, 4, 32
    head_num = 4
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [32, 48, 64]
    actual_cmp_seq_kvlen = [32, 48, 64]
    actual_sel_seq_kvlen = [16, 24, 32]

    rng = np.random.default_rng(104)
    query_np = rng.standard_normal((T, N, D)).astype(np.float16)
    key_np = rng.standard_normal((T, N, D)).astype(np.float32)  # mismatch
    value_np = rng.standard_normal((T, N, D)).astype(np.float16)

    query = Tensor(query_np, dtype=ms.float16)
    key = Tensor(key_np, dtype=ms.float32)  # mismatch
    value = Tensor(value_np, dtype=ms.float16)

    # Generate required masks - conforming to PTA requirements
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, maxSelSkv]
    maxSq = T  # max query sequence length
    maxSkv = T  # max key/value sequence length  
    maxSelSkv = T // 2  # max select sequence length
    atten_mask = Tensor(np.ones((maxSq, maxSkv), dtype=np.bool_))
    topk_mask = Tensor(np.ones((maxSq, maxSelSkv), dtype=np.bool_))
    
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        y = ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                      compress_stride, select_block_size, select_block_count, 
                                      topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                      actual_sel_seq_kvlen)
        y[0].asnumpy()


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_exception_empty_input_tensor(context_mode):
    """
    Feature: Empty input tensor validation
    Description: Input has T == 0
    Expectation: Raises ValueError/RuntimeError/TypeError
    """
    context.set_context(mode=context_mode)
    T, N, D = 0, 4, 32  # empty input T=0
    head_num = 4
    compress_block_size = 16
    compress_stride = 8
    select_block_size = 16
    select_block_count = 1
    scale_value = 1.0
    actual_seq_qlen = [0]
    actual_cmp_seq_kvlen = [0]
    actual_sel_seq_kvlen = [0]

    query_np = np.zeros((T, N, D), dtype=np.float16)
    key_np = np.zeros((T, N, D), dtype=np.float16)
    value_np = np.zeros((T, N, D), dtype=np.float16)

    query = Tensor(query_np, dtype=ms.float16)
    key = Tensor(key_np, dtype=ms.float16)
    value = Tensor(value_np, dtype=ms.float16)

    # Generate required masks - conforming to PTA requirements
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, maxSelSkv]
    maxSq = T  # max query sequence length
    maxSkv = T  # max key/value sequence length  
    maxSelSkv = T // 2  # max select sequence length
    atten_mask = Tensor(np.ones((maxSq, maxSkv), dtype=np.bool_))
    topk_mask = Tensor(np.ones((maxSq, maxSelSkv), dtype=np.bool_))
    
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        y = ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                      compress_stride, select_block_size, select_block_count, 
                                      topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, 
                                      actual_sel_seq_kvlen)
        y[0].asnumpy()


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_inf_inputs_forward_only(context_mode):
    """
    Feature: Robustness with special values (inf)
    Description: Forward-only run with an inf value in input
    Expectation: Produces a valid output tensor with expected shape; no error
    """
    context.set_context(mode=context_mode)
    T, N, D = 64, 4, 32
    head_num = 4
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    actual_seq_qlen = [32, 48, 64]
    actual_cmp_seq_kvlen = [32, 48, 64]
    actual_sel_seq_kvlen = [16, 24, 32]

    rng = np.random.default_rng(11)
    query_np = rng.standard_normal((T, N, D)).astype(np.float16)
    query_np[0, 0, 0] = np.inf  # add inf value
    key_np = rng.standard_normal((T, N, D)).astype(np.float16)
    value_np = rng.standard_normal((T, N, D)).astype(np.float16)

    query = Tensor(query_np, dtype=ms.float16)
    key = Tensor(key_np, dtype=ms.float16)
    value = Tensor(value_np, dtype=ms.float16)

    # Generate required masks - conforming to PTA requirements
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, maxSelSkv]
    maxSq = T  # max query sequence length
    maxSkv = T  # max key/value sequence length  
    maxSelSkv = T // 2  # max select sequence length
    atten_mask = Tensor(np.ones((maxSq, maxSkv), dtype=np.bool_))
    topk_mask = Tensor(np.ones((maxSq, maxSelSkv), dtype=np.bool_))
    
    # Should not raise error
    attention_out, topk_indices_out, softmax_max_out, softmax_sum_out = \
        ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                  compress_stride, select_block_size, select_block_count, 
                                  topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen)
    
    # Check output shapes
    assert softmax_max_out.shape == (T, N, 8)
    assert softmax_sum_out.shape == (T, N, 8)
    assert attention_out.shape == (T, N, D)
    assert topk_indices_out.shape == (T, N * 2, select_block_count)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_nsa_compress_attention_nan_inputs_forward_only(context_mode):
    """
    Feature: Robustness with special values (nan)
    Description: Forward-only run with a nan value in input
    Expectation: Produces a valid output tensor with expected shape; no error
    """
    context.set_context(mode=context_mode)
    T, N, D = 64, 4, 32
    head_num = 4
    compress_block_size = 32  # PTA requirement: currently only supports 32
    compress_stride = 16      # PTA requirement: currently only supports 16
    select_block_size = 64    # PTA requirement: currently only supports 64
    select_block_count = 16   # PTA requirement: currently only supports 16
    scale_value = 1.0 / (D ** 0.5)  # Standard scaling: 1/sqrt(D)
    # Generate actual sequence lengths (prefix sum format as required by PTA)
    batch_sizes = [32, 16, 16]  # [32, 16, 16] for T=64
    actual_seq_qlen = [batch_sizes[0], batch_sizes[0] + batch_sizes[1], batch_sizes[0] + batch_sizes[1] + batch_sizes[2]]
    actual_cmp_seq_kvlen = [batch_sizes[0], batch_sizes[0] + batch_sizes[1], batch_sizes[0] + batch_sizes[1] + batch_sizes[2]]
    actual_sel_seq_kvlen = [batch_sizes[0] // 2, batch_sizes[0] // 2 + batch_sizes[1] // 2, batch_sizes[0] // 2 + batch_sizes[1] // 2 + batch_sizes[2] // 2]

    rng = np.random.default_rng(12)
    # PTA interface requires query, key, value to have the same head count
    query_np = rng.standard_normal((T, head_num, D)).astype(np.float16)
    query_np[0, 0, 1] = np.nan  # add nan value
    key_np = rng.standard_normal((T, head_num, D)).astype(np.float16)
    value_np = rng.standard_normal((T, head_num, D)).astype(np.float16)

    query = Tensor(query_np, dtype=ms.float16)
    key = Tensor(key_np, dtype=ms.float16)
    value = Tensor(value_np, dtype=ms.float16)

    # Generate required masks - conforming to PTA requirements
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, maxSelSkv]
    maxSq = T  # max query sequence length
    maxSkv = T  # max key/value sequence length  
    maxSelSkv = T // 2  # max select sequence length
    atten_mask = Tensor(np.ones((maxSq, maxSkv), dtype=np.bool_))
    topk_mask = Tensor(np.ones((maxSq, maxSelSkv), dtype=np.bool_))
    
    # Should not raise error
    attention_out, topk_indices_out, softmax_max_out, softmax_sum_out = \
        ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, 
                                  compress_stride, select_block_size, select_block_count, 
                                  topk_mask, atten_mask, actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen)
    
    # Check output shapes
    assert softmax_max_out.shape == (T, N, 8)
    assert softmax_sum_out.shape == (T, N, 8)
    assert attention_out.shape == (T, N, D)
    assert topk_indices_out.shape == (T, N * 2, select_block_count)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
          card_mark="onecard", essential_mark="unessential")
def test_nsa_compress_attention_dynamic_shape_TEST_OP():
    """
    Feature: Dynamic-shape verification via TEST_OP
    Description: Run two representative input sets to exercise dynamic behavior
    Expectation: Executes successfully with correct output shapes; no crash
    """
    # Case 1 - conforming to PTA interface requirements
    T1, D1 = 64, 32
    head_num1 = 4
    compress_block_size1 = 32  # PTA requirement: currently only supports 32
    compress_stride1 = 16      # PTA requirement: currently only supports 16
    select_block_size1 = 64    # PTA requirement: currently only supports 64
    select_block_count1 = 16   # PTA requirement: currently only supports 16
    scale_value1 = 1.0 / (D1 ** 0.5)  # Standard scaling: 1/sqrt(D)
    # Generate actual sequence lengths (prefix sum format as required by PTA)
    batch_sizes1 = [32, 16, 16]  # [32, 16, 16] for T1=64
    actual_seq_qlen1 = [batch_sizes1[0], batch_sizes1[0] + batch_sizes1[1], batch_sizes1[0] + batch_sizes1[1] + batch_sizes1[2]]
    actual_cmp_seq_kvlen1 = [batch_sizes1[0], batch_sizes1[0] + batch_sizes1[1], batch_sizes1[0] + batch_sizes1[1] + batch_sizes1[2]]
    actual_sel_seq_kvlen1 = [batch_sizes1[0] // 2, batch_sizes1[0] // 2 + batch_sizes1[1] // 2, batch_sizes1[0] // 2 + batch_sizes1[1] // 2 + batch_sizes1[2] // 2]

    rng1 = np.random.default_rng(7001)
    # PTA interface requires query, key, value to have the same head count
    query1 = rng1.standard_normal((T1, head_num1, D1)).astype(np.float16)
    key1 = rng1.standard_normal((T1, head_num1, D1)).astype(np.float16)
    value1 = rng1.standard_normal((T1, head_num1, D1)).astype(np.float16)

    # Case 2 - conforming to PTA interface requirements
    T2, D2 = 128, 64
    head_num2 = 8
    compress_block_size2 = 32  # PTA requirement: currently only supports 32
    compress_stride2 = 16      # PTA requirement: currently only supports 16
    select_block_size2 = 64    # PTA requirement: currently only supports 64
    select_block_count2 = 16   # PTA requirement: currently only supports 16
    scale_value2 = 1.0 / (D2 ** 0.5)  # Standard scaling: 1/sqrt(D)
    # Generate actual sequence lengths (prefix sum format as required by PTA)
    batch_sizes2 = [64, 32, 32]  # [64, 32, 32] for T2=128
    actual_seq_qlen2 = [batch_sizes2[0], batch_sizes2[0] + batch_sizes2[1], batch_sizes2[0] + batch_sizes2[1] + batch_sizes2[2]]
    actual_cmp_seq_kvlen2 = [batch_sizes2[0], batch_sizes2[0] + batch_sizes2[1], batch_sizes2[0] + batch_sizes2[1] + batch_sizes2[2]]
    actual_sel_seq_kvlen2 = [batch_sizes2[0] // 2, batch_sizes2[0] // 2 + batch_sizes2[1] // 2, batch_sizes2[0] // 2 + batch_sizes2[1] // 2 + batch_sizes2[2] // 2]

    rng2 = np.random.default_rng(7002)
    # PTA interface requires query, key, value to have the same head count
    query2 = rng2.standard_normal((T2, head_num2, D2)).astype(np.float16)
    key2 = rng2.standard_normal((T2, head_num2, D2)).astype(np.float16)
    value2 = rng2.standard_normal((T2, head_num2, D2)).astype(np.float16)

    # Generate required masks for both cases - conforming to PTA requirements
    # PTA requirement: atten_mask shape [maxSq, maxSkv], topk_mask shape [maxSq, maxSelSkv]
    maxSq1, maxSkv1, maxSelSkv1 = T1, T1, T1 // 2
    maxSq2, maxSkv2, maxSelSkv2 = T2, T2, T2 // 2
    atten_mask1 = Tensor(np.ones((maxSq1, maxSkv1), dtype=np.bool_))
    topk_mask1 = Tensor(np.ones((maxSq1, maxSelSkv1), dtype=np.bool_))
    atten_mask2 = Tensor(np.ones((maxSq2, maxSkv2), dtype=np.bool_))
    topk_mask2 = Tensor(np.ones((maxSq2, maxSelSkv2), dtype=np.bool_))

    TEST_OP(
        nsa_compress_attention_forward_func,
        [[Tensor(query1, ms.float16), Tensor(key1, ms.float16), Tensor(value1, ms.float16), 
          scale_value1, head_num1, compress_block_size1, compress_stride1, select_block_size1, 
          select_block_count1, topk_mask1, atten_mask1, actual_seq_qlen1, actual_cmp_seq_kvlen1, actual_sel_seq_kvlen1],
         [Tensor(query2, ms.float16), Tensor(key2, ms.float16), Tensor(value2, ms.float16), 
          scale_value2, head_num2, compress_block_size2, compress_stride2, select_block_size2, 
          select_block_count2, topk_mask2, atten_mask2, actual_seq_qlen2, actual_cmp_seq_kvlen2, 
          actual_sel_seq_kvlen2]],
        disable_mode=["GRAPH_MODE_GE"],
        disable_case=["EmptyTensor", "ScalarTensor"],
        case_config={"disable_input_check": True},
    )