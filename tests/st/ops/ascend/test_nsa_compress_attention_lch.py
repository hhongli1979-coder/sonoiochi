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
"""Test nsa_compress_attention operator accuracy comparison between MindSpore and torch_cpu"""
import pytest
import torch
import numpy as np
import mindspore as ms
from mindspore import ops, Tensor
import mindspore.context as context
from tests.mark_utils import arg_mark
from tests.st.utils import test_utils
from tests.st.utils.test_utils import double_golden_compare

try:
    from einops import rearrange
    HAS_EINOPS = True
except ImportError:
    raise ValueError("einops not found")

TOPK_CHECK_OUT_SUFFIX = 2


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


@test_utils.run_with_cell
def nsa_compress_attention_backward_func(query, key, value, scale_value, head_num, compress_block_size,
                                         compress_stride, select_block_size, select_block_count,
                                         topk_mask=None, atten_mask=None, actual_seq_qlen=None,
                                         actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None):
    """MindSpore backward function wrapper"""
    return ms.grad(nsa_compress_attention_forward_func, (0, 1, 2))(
        query, key, value, scale_value, head_num, compress_block_size, compress_stride,
        select_block_size, select_block_count, topk_mask, atten_mask,
        actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen)


def get_cu_seqlens(seqlens_list):
    """Get cumulative sequence lengths from prefix-sum inputs.

    The incoming list is already a prefix-sum per test usage (e.g., [s1, s1+s2, ...]).
    We simply prepend a leading zero to form the cumulative index array expected by slicing.
    """
    cu = torch.zeros(len(seqlens_list) + 1, dtype=torch.int32)
    if len(seqlens_list) > 0:
        cu[1:] = torch.as_tensor(seqlens_list, dtype=torch.int32)
    return cu


def broadcast_kv(n1, n2, kv_tensor, dtype):
    """Broadcast KV tensor from n2 to n1"""
    factor = n1 // n2
    kv_shape = kv_tensor.shape
    B = kv_shape[0]
    S = kv_shape[2]
    D = kv_shape[3]
    kv_res = torch.zeros([B, n1, S, D]).to(dtype)
    for i in range(n1):
        j = i // factor
        kv_res[:, i:i + 1, :, :] = kv_tensor[:, j:j + 1, :, :]
    return kv_res


def tsoftmax(x):
    """Compute softmax with max and sum"""
    x_max = torch.max(x, dim=-1, keepdims=True)[0]
    x_sub = x.sub(x_max)
    y = torch.exp(x_sub)
    x_sum = y.sum(dim=-1, keepdims=True)
    ans = y.div(x_sum)
    return ans, x_max, x_sum


def tforward(q, k, v, atten_mask, scale):
    """Forward computation"""
    qk = torch.matmul(q, k.permute(0, 1, 3, 2)).mul(scale)
    # Handle atten_mask: can be torch.tensor([0]) when None, or 2D tensor
    if atten_mask.numel() == 1 and atten_mask.item() == 0:
        # Original atten_mask was None, skip mask application
        pass
    else:
        # atten_mask is 2D [s1, s2], need to expand to [1, 1, s1, s2] for broadcasting
        if len(atten_mask.shape) == 2:
            atten_mask = atten_mask.unsqueeze(0).unsqueeze(0)
        qk = qk + atten_mask.bool() * (-40000.0)
    softmax_res, x_max, x_sum = tsoftmax(qk)
    # Ensure softmax_res has the same dtype as v to avoid type mismatch in matmul
    softmax_res = softmax_res.to(v.dtype)
    y = torch.matmul(softmax_res, v)
    return y, softmax_res, x_max, x_sum


def compute_impscore(softmax_res, topk_mask, sel_kv_len, m, n, n2, g):
    """Compute importance score"""
    s1 = int(softmax_res.shape[-2])  # 1,n1,s1,s2
    s2 = int(softmax_res.shape[-1])  # 1,n1,s1,s2
    outer_loop = sel_kv_len
    inner_loop = m + n - 1
    trans = softmax_res.permute(0, 1, 3, 2)  # 1,n1,s2,s1
    sum_res = torch.zeros([int(softmax_res.shape[0]), int(softmax_res.shape[1]),
                          outer_loop, s1])  # 1,n1,selKVLen,s1
    for i in range(outer_loop, 0, -1):
        dst_idx = i - 1
        for j in range(inner_loop):
            if j < inner_loop / 2:
                times = j + 1
            else:
                times = inner_loop - j
            times = min(times, n)
            if m * i - j >= s2 or m * i - j < 0:
                continue
            sum_res[:, :, dst_idx] += trans[:, :, m * i - j] * times
    trans_back = sum_res.permute(0, 1, 3, 2)  # 1, n1, s1, selKVLen
    # Use reshape instead of view to handle non-contiguous tensors
    trans_back = trans_back.reshape(1, n2, g, s1, -1)
    trans_back = trans_back.sum(dim=2)  # 1, n2, s1, selKVLen
    if topk_mask is None:
        res = trans_back
    else:
        res = trans_back.masked_fill(topk_mask.to(torch.bool), value=23333.0)
    return res


def torch_cpu_generate_golden(q, k, v, scale_value, head_num, compress_block_size, compress_stride,
                               select_block_size, select_block_count, topk_mask, atten_mask,
                               actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen):
    """Generate golden output using torch CPU (strictly following torch_npu generate_golden)"""
    S1 = q.shape[0]
    N1 = q.shape[1]
    D2 = v.shape[2]
    N2 = v.shape[1]
    B = len(actual_cmp_seq_kvlen)
    m = select_block_size // compress_stride
    n = compress_block_size // compress_stride
    G = N1 // N2

    atten_out = torch.zeros(S1, N1, D2)
    topk_indices = torch.zeros(S1, N2, select_block_count)
    topk_indices_with_n = torch.zeros(S1, N2, select_block_count + TOPK_CHECK_OUT_SUFFIX)
    softmax_max = torch.empty(0)
    softmax_sum = torch.empty(0)

    cu_seqlens_q = get_cu_seqlens(actual_seq_qlen)
    cu_seqlens_k = get_cu_seqlens(actual_cmp_seq_kvlen)

    for i in range(B):
        qi = q[cu_seqlens_q[i]:cu_seqlens_q[i + 1]]
        ki = k[cu_seqlens_k[i]:cu_seqlens_k[i + 1]]
        vi = v[cu_seqlens_k[i]:cu_seqlens_k[i + 1]]
        if HAS_EINOPS:
            qi = rearrange(qi, 's n d -> 1 n s d')
            ki = rearrange(ki, 's n d -> 1 n s d')
            vi = rearrange(vi, 's n d -> 1 n s d')
        else:
            qi = qi.unsqueeze(0)
            ki = ki.unsqueeze(0)
            vi = vi.unsqueeze(0)

        if not (N1 == N2):
            ki = broadcast_kv(N1, N2, ki, ki.dtype)
            vi = broadcast_kv(N1, N2, vi, vi.dtype)

        # Get actual sequence lengths for current batch
        cur_seq_q_len = cu_seqlens_q[i + 1] - cu_seqlens_q[i]
        cur_cmp_seq_k_len = cu_seqlens_k[i + 1] - cu_seqlens_k[i]
        cur_sel_seq_k = actual_sel_seq_kvlen[i]

        # atten_mask should match the actual shapes of qi and ki
        # atten_mask shape is [maxS1, maxS2], need to crop to [cur_seq_q_len, cur_cmp_seq_k_len]
        if atten_mask is None:
            atten_maski = torch.tensor([0])
        else:
            atten_maski = atten_mask[:cur_seq_q_len, :cur_cmp_seq_k_len]

        outi_golden, softmax_resi, x_maxi, x_sumi = tforward(qi, ki, vi, atten_maski, scale_value)

        # topk_mask should match the actual shape
        if topk_mask is None:
            topk_maski = None
        else:
            # If provided mask doesn't match current [cur_seq_q_len, cur_sel_seq_k],
            # regenerate a simple mask consistent with get_topk_mask semantics:
            # diagonal True and first column True.
            if (topk_mask.shape[0] != cur_seq_q_len) or (topk_mask.shape[1] != cur_sel_seq_k):
                topk_maski = torch.zeros(cur_seq_q_len, cur_sel_seq_k, dtype=torch.bool)
                diag_len = min(cur_seq_q_len, cur_sel_seq_k)
                if diag_len > 0:
                    idx = torch.arange(diag_len)
                    topk_maski[idx, idx] = True
                topk_maski[:, 0] = True
            else:
                topk_maski = topk_mask
        importance_score_i = compute_impscore(softmax_resi, topk_maski,
                                            actual_sel_seq_kvlen[i], m, n, N2, G)
        values, topki_total = torch.sort(importance_score_i, descending=True, stable=True, dim=-1)
        topki = topki_total[:, :, :, :select_block_count]  # 1, n2, s1, select_count
        topki_with_n = topki_total[:, :, :, :select_block_count + TOPK_CHECK_OUT_SUFFIX]  # 1, n2, s1, select_count + TOPK_CHECK_OUT_SUFFIX

        if HAS_EINOPS:
            atten_out[cu_seqlens_q[i]:cu_seqlens_q[i + 1]] = rearrange(outi_golden, '1 n s d -> s n d')
            topk_indices[cu_seqlens_q[i]:cu_seqlens_q[i + 1]] = rearrange(topki, '1 n s d -> s n d')
            topk_indices_with_n[cu_seqlens_q[i]:cu_seqlens_q[i + 1]] = rearrange(topki_with_n, '1 n s d -> s n d')
        else:
            atten_out[cu_seqlens_q[i]:cu_seqlens_q[i + 1]] = outi_golden.squeeze(0)
            topk_indices[cu_seqlens_q[i]:cu_seqlens_q[i + 1]] = topki.squeeze(0).permute(1, 0, 2)
            topk_indices_with_n[cu_seqlens_q[i]:cu_seqlens_q[i + 1]] = topki_with_n.squeeze(0).permute(1, 0, 2)

        x_maxi = x_maxi.broadcast_to(1, N1, cur_seq_q_len, 8).contiguous().view(-1)
        x_sumi = x_sumi.broadcast_to(1, N1, cur_seq_q_len, 8).contiguous().view(-1)
        softmax_max = torch.cat([softmax_max, x_maxi], dim=0)
        softmax_sum = torch.cat([softmax_sum, x_sumi], dim=0)

    # Reshape softmax_max and softmax_sum to match MindSpore output shape (T, N, 8)
    softmax_max = softmax_max.reshape(S1, N1, 8)
    softmax_sum = softmax_sum.reshape(S1, N1, 8)

    return atten_out, topk_indices.to(torch.int32), softmax_max, softmax_sum, topk_indices_with_n.to(torch.int32)


def torch_cpu_forward_backward(query, key, value, scale_value, head_num, compress_block_size,
                                compress_stride, select_block_size, select_block_count,
                                topk_mask=None, atten_mask=None, actual_seq_qlen=None,
                                actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None):
    """Torch CPU forward and backward computation"""
    query = query.clone().detach().requires_grad_(True)
    key = key.clone().detach().requires_grad_(True)
    value = value.clone().detach().requires_grad_(True)

    # Forward pass
    attention_out, topk_indices_out, softmax_max_out, softmax_sum_out, topk_indices_with_n_out = torch_cpu_generate_golden(
        query, key, value, scale_value, head_num, compress_block_size, compress_stride,
        select_block_size, select_block_count, topk_mask, atten_mask,
        actual_seq_qlen, actual_cmp_seq_kvlen, actual_sel_seq_kvlen)

    # Backward pass
    loss = attention_out.sum()
    loss.backward()

    forward_out = (attention_out.detach(), topk_indices_out.detach(),
                  softmax_max_out.detach(), softmax_sum_out.detach(), topk_indices_with_n_out.detach())
    backward_out = (query.grad.detach(), key.grad.detach(), value.grad.detach())

    return forward_out, backward_out


def get_qkv(T1, T2, N1, N2, D1, D2, dtype=np.float16):
    """Generate random query, key, value tensors

    Args:
        dtype: numpy dtype for generating data (np.float16 or np.float32)
               For bfloat16, use np.float32 and convert via torch
    """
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


def get_torch_tensors(query_np, key_np, value_np, topk_mask_np=None, atten_mask_np=None, dtype='fp16', target_dtype='fp32'):
    """Convert numpy arrays to PyTorch tensors

    Args:
        dtype: Source dtype ('fp16' or 'bf16') - used to determine conversion method
        target_dtype: Target dtype for tensors ('fp32', 'fp16', or 'bf16')
    """
    if target_dtype == 'fp32':
        torch_dtype = torch.float32
        # Direct conversion for fp32
        pt_query = torch.tensor(query_np, dtype=torch_dtype) if query_np is not None else None
        pt_key = torch.tensor(key_np, dtype=torch_dtype) if key_np is not None else None
        pt_value = torch.tensor(value_np, dtype=torch_dtype) if value_np is not None else None
    elif target_dtype == 'fp16':
        # For fp16, convert via torch to ensure proper precision handling
        pt_query = torch.from_numpy(query_np).to(torch.float16) if query_np is not None else None
        pt_key = torch.from_numpy(key_np).to(torch.float16) if key_np is not None else None
        pt_value = torch.from_numpy(value_np).to(torch.float16) if value_np is not None else None
    elif target_dtype == 'bf16':
        # For bf16, convert via torch to ensure proper precision handling
        pt_query = torch.from_numpy(query_np).to(torch.bfloat16) if query_np is not None else None
        pt_key = torch.from_numpy(key_np).to(torch.bfloat16) if key_np is not None else None
        pt_value = torch.from_numpy(value_np).to(torch.bfloat16) if value_np is not None else None
    else:
        torch_dtype = torch.float32
        pt_query = torch.tensor(query_np, dtype=torch_dtype) if query_np is not None else None
        pt_key = torch.tensor(key_np, dtype=torch_dtype) if key_np is not None else None
        pt_value = torch.tensor(value_np, dtype=torch_dtype) if value_np is not None else None

    pt_topk_mask = torch.tensor(topk_mask_np, dtype=torch.bool) if topk_mask_np is not None else None
    pt_atten_mask = torch.tensor(atten_mask_np, dtype=torch.bool) if atten_mask_np is not None else None

    return pt_query, pt_key, pt_value, pt_topk_mask, pt_atten_mask


def check_topk_in_range(golden_topk_with_n, actual_topk):
    """
    Check if all indices in actual_topk are within the top(k+2) range from golden_topk_with_n.

    Args:
        golden_topk_with_n: CPU top(k+2) indices, shape [S1, N2, k+2]
        actual_topk: MindSpore topk indices, shape [S1, N2, k]

    Returns:
        bool: True if all actual_topk indices are in golden_topk_with_n, False otherwise
    """
    golden_topk_with_n_np = golden_topk_with_n.cpu().numpy() if isinstance(golden_topk_with_n, torch.Tensor) else golden_topk_with_n
    actual_topk_np = actual_topk.asnumpy() if isinstance(actual_topk, ms.Tensor) else actual_topk

    if golden_topk_with_n_np.shape[:2] != actual_topk_np.shape[:2]:
        print(f"Shape mismatch: golden_topk_with_n={golden_topk_with_n_np.shape}, actual_topk={actual_topk_np.shape}")
        return False

    S1, N2 = actual_topk_np.shape[:2]
    k = actual_topk_np.shape[2]
    k_plus_2 = golden_topk_with_n_np.shape[2]

    for s in range(S1):
        for n in range(N2):
            golden_set = set(golden_topk_with_n_np[s, n, :])
            actual_indices = actual_topk_np[s, n, :]
            for idx in actual_indices:
                if idx not in golden_set:
                    print(f"Index {idx} at position [{s}, {n}] not in top{k_plus_2} set: {golden_set}")
                    return False
    return True


def _ms_forward_backward(context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np,
                         scale_value, head_num, compress_block_size, compress_stride,
                         select_block_size, select_block_count, actual_seq_qlen,
                         actual_cmp_seq_kvlen, actual_sel_seq_kvlen, dtype=ms.float16):
    """Run forward and backward in MindSpore with numpy inputs"""
    context.set_context(mode=context_mode)
    query = Tensor(query_np, dtype=dtype)
    key = Tensor(key_np, dtype=dtype)
    value = Tensor(value_np, dtype=dtype)
    topk_mask = Tensor(topk_mask_np, dtype=ms.bool_) if topk_mask_np is not None else None
    atten_mask = Tensor(atten_mask_np, dtype=ms.bool_) if atten_mask_np is not None else None

    # Forward
    f_out = nsa_compress_attention_forward_func(
        query, key, value, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=topk_mask, atten_mask=atten_mask,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # Backward
    b_out = nsa_compress_attention_backward_func(
        query, key, value, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=topk_mask, atten_mask=atten_mask,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    return f_out, b_out


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize('dtype', ['fp16', 'bf16'])
def test_nsa_compress_attention_forward_backward(context_mode, dtype):
    """
    Feature: nsa_compress_attention operator forward/backward accuracy comparison
    Description: Compare MindSpore nsa_compress_attention results with torch_cpu
    Expectation: Outputs match within tolerance between MindSpore and torch_cpu
    """
    # Test case based on torch_npu test case
    T1, T2 = 2633, 4072
    N1, N2 = 7, 7
    D1, D2 = 8, 7

    # Generate input data with appropriate dtype to avoid precision loss
    if dtype == 'fp16':
        query_np, key_np, value_np = get_qkv(T1, T2, N1, N2, D1, D2, dtype=np.float16)
    else:  # bf16
        # For bfloat16, generate float32 data, convert to bfloat16 and back to float32
        # This ensures the data is exactly representable in bfloat16
        query_np, key_np, value_np = get_qkv(T1, T2, N1, N2, D1, D2, dtype=np.float32)
        query_np = torch.from_numpy(query_np).to(torch.bfloat16).to(torch.float32).numpy()
        key_np = torch.from_numpy(key_np).to(torch.bfloat16).to(torch.float32).numpy()
        value_np = torch.from_numpy(value_np).to(torch.bfloat16).to(torch.float32).numpy()

    scale_value = 0.3
    head_num = 7
    compress_block_size = 32
    compress_stride = 16
    select_block_size = 64
    select_block_count = 16

    # Generate masks
    S1, S2 = 1384, 567
    topk_mask_np = get_topk_mask(S1, S2)
    atten_mask_np = get_atten_mask(1384, 2266)

    # Actual sequence lengths (prefix sum)
    actual_seq_qlen = [1384, 2633]
    actual_cmp_seq_kvlen = [2266, 4072]
    actual_sel_seq_kvlen = [567, 1019]

    # MindSpore forward and backward
    ms_dtype = ms.float16 if dtype == 'fp16' else ms.bfloat16
    ms_f_out, ms_b_out = _ms_forward_backward(
        context_mode, query_np, key_np, value_np, topk_mask_np, atten_mask_np,
        scale_value, head_num, compress_block_size, compress_stride,
        select_block_size, select_block_count, actual_seq_qlen,
        actual_cmp_seq_kvlen, actual_sel_seq_kvlen, ms_dtype)

    # Torch CPU baselines: float32 (golden) and same dtype as MindSpore (gpu)
    # Golden: float32
    pt_query_fp32, pt_key_fp32, pt_value_fp32, pt_topk_mask, pt_atten_mask = get_torch_tensors(
        query_np, key_np, value_np, topk_mask_np, atten_mask_np, dtype, target_dtype='fp32')
    torch_f_out_fp32, torch_b_out_fp32 = torch_cpu_forward_backward(
        pt_query_fp32, pt_key_fp32, pt_value_fp32, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=pt_topk_mask, atten_mask=pt_atten_mask,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # GPU: same dtype as MindSpore
    pt_query_gpu, pt_key_gpu, pt_value_gpu, _, _ = get_torch_tensors(
        query_np, key_np, value_np, topk_mask_np, atten_mask_np, dtype, target_dtype=dtype)
    torch_f_out_gpu, torch_b_out_gpu = torch_cpu_forward_backward(
        pt_query_gpu, pt_key_gpu, pt_value_gpu, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=pt_topk_mask, atten_mask=pt_atten_mask,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # Compare forward outputs using double_golden_compare
    # attention_out, topk_indices_out, softmax_max_out, softmax_sum_out
    golden_attention = torch_f_out_fp32[0]  # float32
    gpu_attention = torch_f_out_gpu[0]  # same dtype as MindSpore
    actual_attention = ms_f_out[0]
    assert double_golden_compare(golden_attention, gpu_attention, actual_attention)

    # topk_indices_out should be within top(k+2) range from CPU
    golden_topk_with_n = torch_f_out_fp32[4]  # use fp32 baseline: top(k+2) indices
    actual_topk = ms_f_out[1]
    assert check_topk_in_range(golden_topk_with_n, actual_topk), "topk_indices_out not in top(k+2) range"

    golden_softmax_max = torch_f_out_fp32[2]  # float32, shape (T, N, 8)
    gpu_softmax_max = torch_f_out_gpu[2]  # same dtype as MindSpore, shape (T, N, 8)
    actual_softmax_max = ms_f_out[2]  # shape (T, N, 8)
    assert double_golden_compare(golden_softmax_max, gpu_softmax_max, actual_softmax_max)

    golden_softmax_sum = torch_f_out_fp32[3]  # float32, shape (T, N, 8)
    gpu_softmax_sum = torch_f_out_gpu[3]  # same dtype as MindSpore, shape (T, N, 8)
    actual_softmax_sum = ms_f_out[3]  # shape (T, N, 8)
    assert double_golden_compare(golden_softmax_sum, gpu_softmax_sum, actual_softmax_sum)

    # Compare backward outputs using double_golden_compare
    golden_grad_query = torch_b_out_fp32[0]  # float32
    gpu_grad_query = torch_b_out_gpu[0]  # same dtype as MindSpore
    actual_grad_query = ms_b_out[0]
    assert double_golden_compare(golden_grad_query, gpu_grad_query, actual_grad_query)

    golden_grad_key = torch_b_out_fp32[1]  # float32
    gpu_grad_key = torch_b_out_gpu[1]  # same dtype as MindSpore
    actual_grad_key = ms_b_out[1]
    assert double_golden_compare(golden_grad_key, gpu_grad_key, actual_grad_key)

    golden_grad_value = torch_b_out_fp32[2]  # float32
    gpu_grad_value = torch_b_out_gpu[2]  # same dtype as MindSpore
    actual_grad_value = ms_b_out[2]
    assert double_golden_compare(golden_grad_value, gpu_grad_value, actual_grad_value)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize('dtype', ['fp16', 'bf16'])
def test_nsa_compress_attention_no_mask(context_mode, dtype):
    """
    Feature: nsa_compress_attention operator forward/backward accuracy comparison without masks
    Description: Compare MindSpore nsa_compress_attention results with torch_cpu (no masks)
    Expectation: Outputs match within tolerance between MindSpore and torch_cpu
    """
    # Simple test case
    T1, T2 = 256, 256
    N1, N2 = 8, 8
    D1, D2 = 128, 128

    # Generate input data with appropriate dtype to avoid precision loss
    if dtype == 'fp16':
        query_np, key_np, value_np = get_qkv(T1, T2, N1, N2, D1, D2, dtype=np.float16)
    else:  # bf16
        # For bfloat16, generate float32 data, convert to bfloat16 and back to float32
        # This ensures the data is exactly representable in bfloat16
        query_np, key_np, value_np = get_qkv(T1, T2, N1, N2, D1, D2, dtype=np.float32)
        query_np = torch.from_numpy(query_np).to(torch.bfloat16).to(torch.float32).numpy()
        key_np = torch.from_numpy(key_np).to(torch.bfloat16).to(torch.float32).numpy()
        value_np = torch.from_numpy(value_np).to(torch.bfloat16).to(torch.float32).numpy()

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

    # MindSpore forward and backward
    ms_dtype = ms.float16 if dtype == 'fp16' else ms.bfloat16
    ms_f_out, ms_b_out = _ms_forward_backward(
        context_mode, query_np, key_np, value_np, None, None,
        scale_value, head_num, compress_block_size, compress_stride,
        select_block_size, select_block_count, actual_seq_qlen,
        actual_cmp_seq_kvlen, actual_sel_seq_kvlen, ms_dtype)

    # Torch CPU baselines: float32 (golden) and same dtype as MindSpore (gpu)
    # Golden: float32
    pt_query_fp32, pt_key_fp32, pt_value_fp32, _, _ = get_torch_tensors(
        query_np, key_np, value_np, None, None, dtype, target_dtype='fp32')
    torch_f_out_fp32, torch_b_out_fp32 = torch_cpu_forward_backward(
        pt_query_fp32, pt_key_fp32, pt_value_fp32, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=None, atten_mask=None,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # GPU: same dtype as MindSpore
    pt_query_gpu, pt_key_gpu, pt_value_gpu, _, _ = get_torch_tensors(
        query_np, key_np, value_np, None, None, dtype, target_dtype=dtype)
    torch_f_out_gpu, torch_b_out_gpu = torch_cpu_forward_backward(
        pt_query_gpu, pt_key_gpu, pt_value_gpu, scale_value, head_num, compress_block_size,
        compress_stride, select_block_size, select_block_count,
        topk_mask=None, atten_mask=None,
        actual_seq_qlen=actual_seq_qlen, actual_cmp_seq_kvlen=actual_cmp_seq_kvlen,
        actual_sel_seq_kvlen=actual_sel_seq_kvlen)

    # Compare forward outputs using double_golden_compare
    golden_attention = torch_f_out_fp32[0]  # float32
    gpu_attention = torch_f_out_gpu[0]  # same dtype as MindSpore
    actual_attention = ms_f_out[0]
    assert double_golden_compare(golden_attention, gpu_attention, actual_attention)

    # topk_indices_out should be within top(k+2) range from CPU
    golden_topk_with_n = torch_f_out_fp32[4]  # use fp32 baseline: top(k+2) indices
    actual_topk = ms_f_out[1]
    assert check_topk_in_range(golden_topk_with_n, actual_topk), "topk_indices_out not in top(k+2) range"

    golden_softmax_max = torch_f_out_fp32[2]  # float32, shape (T, N, 8)
    gpu_softmax_max = torch_f_out_gpu[2]  # same dtype as MindSpore, shape (T, N, 8)
    actual_softmax_max = ms_f_out[2]  # shape (T, N, 8)
    assert double_golden_compare(golden_softmax_max, gpu_softmax_max, actual_softmax_max)

    golden_softmax_sum = torch_f_out_fp32[3]  # float32, shape (T, N, 8)
    gpu_softmax_sum = torch_f_out_gpu[3]  # same dtype as MindSpore, shape (T, N, 8)
    actual_softmax_sum = ms_f_out[3]  # shape (T, N, 8)
    assert double_golden_compare(golden_softmax_sum, gpu_softmax_sum, actual_softmax_sum)

    # Compare backward outputs using double_golden_compare
    golden_grad_query = torch_b_out_fp32[0]  # float32
    gpu_grad_query = torch_b_out_gpu[0]  # same dtype as MindSpore
    actual_grad_query = ms_b_out[0]
    assert double_golden_compare(golden_grad_query, gpu_grad_query, actual_grad_query)

    golden_grad_key = torch_b_out_fp32[1]  # float32
    gpu_grad_key = torch_b_out_gpu[1]  # same dtype as MindSpore
    actual_grad_key = ms_b_out[1]
    assert double_golden_compare(golden_grad_key, gpu_grad_key, actual_grad_key)

    golden_grad_value = torch_b_out_fp32[2]  # float32
    gpu_grad_value = torch_b_out_gpu[2]  # same dtype as MindSpore
    actual_grad_value = ms_b_out[2]
    assert double_golden_compare(golden_grad_value, gpu_grad_value, actual_grad_value)
