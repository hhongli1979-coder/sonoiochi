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
import pytest
import os
import numpy as np
import mindspore as ms
import mindspore.common.dtype as mstype
from mindspore import ops, Tensor, context
from mindspore.ops.functional import flash_attention_score
import torch
import torch_npu
from mindspore.nn import Cell
from mindspore.ops.composite import GradOperation
from mindspore import JitConfig

class Grad(Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.network = network
        self.grad = GradOperation(get_all=True, sens_param=True)

    def construct(self, *inputs):
        return self.grad(self.network)(*inputs)


class FlashAttentionScore(Cell):
    def __init__(self, ):
        super(FlashAttentionScore, self).__init__()

    def construct(self, query, key, value, head_num, real_shift = None, drop_mask = None, padding_mask = None,
                  attn_mask = None, prefix = None, actual_seq_qlen = None, actual_seq_kvlen = None,
                  keep_prob = 0.9, input_layout = 'BSH', pre_tokens = 65536, next_tokens = 65536,
                  scalar_value = 1.0, inner_precise = 0, sparse_mode = 0):
        return flash_attention_score(query, key, value, head_num, real_shift, drop_mask, padding_mask, attn_mask,
                                     prefix, actual_seq_qlen, actual_seq_kvlen, keep_prob, scalar_value, pre_tokens,
                                     next_tokens, inner_precise, input_layout, sparse_mode)


def generate_inputs(B, N1, N2, S1, S2, D, input_layout, dtype, pre_tokens=65536, next_tokens=65536, return_tensor=True):
    min_value = -1
    max_value = 1
    if input_layout == "BSH":
        query = np.random.uniform(min_value, max_value, [B, S1, N1 * D])
        key = np.random.uniform(min_value, max_value, [B, S2, N2 * D])
        value = np.random.uniform(min_value, max_value, [B, S2, N2 * D])
        dx = np.random.uniform(min_value, max_value, [B, S1, N1 * D])
    elif input_layout == "BNSD":
        query = np.random.uniform(min_value, max_value, [B, N1, S1, D])
        key = np.random.uniform(min_value, max_value, [B, N2, S2, D])
        value = np.random.uniform(min_value, max_value, [B, N2, S2, D])
        dx = np.random.uniform(min_value, max_value, [B, N1, S1, D])
    elif input_layout == "SBH":
        query = np.random.uniform(min_value, max_value, [S1, B, N1 * D])
        key = np.random.uniform(min_value, max_value, [S2, B, N2 * D])
        value = np.random.uniform(min_value, max_value, [S2, B, N2 * D])
        dx = np.random.uniform(min_value, max_value, [S1, B, N1 * D])
    elif input_layout == "BSND":
        query = np.random.uniform(min_value, max_value, [B, S1, N1, D])
        key = np.random.uniform(min_value, max_value, [B, S2, N2, D])
        value = np.random.uniform(min_value, max_value, [B, S2, N2, D])
        dx = np.random.uniform(min_value, max_value, [B, S1, N1, D])
    elif input_layout == "TND":
        query = np.random.uniform(min_value, max_value, [B * S1, N1, D])
        key = np.random.uniform(min_value, max_value, [B * S2, N2, D])
        value = np.random.uniform(min_value, max_value, [B * S2, N2, D])
        dx = np.random.uniform(min_value, max_value, [B * S1, N1, D])
    else:
        raise ValueError(f"input_layout is invalid.")
    real_shift = None
    attn_mask_u = np.triu(np.ones([B, 1, S1, S2], dtype=np.bool), k=next_tokens + 1)
    attn_mask_l = np.triu(np.ones([B, 1, S1, S2], dtype=np.bool), k=pre_tokens - 1)
    attn_mask = attn_mask_l + attn_mask_u
    prefix = None
    if return_tensor:
        return Tensor(query, dtype=dtype), Tensor(key, dtype=dtype), Tensor(value, dtype=dtype), real_shift, \
        Tensor(attn_mask, dtype=mstype.uint8), prefix, Tensor(dx, dtype=dtype)
    return query, key, value, real_shift, attn_mask, prefix,dx



@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
@pytest.mark.parametrize('input_layout', ["BNSD"])
@pytest.mark.parametrize('dtype', [mstype.bfloat16])
def test_ops_flash_attention_score(mode, input_layout, dtype):
    """
    Feature: Pyboost function.
    Description: Test function flash attention score forward and backward.
    Expectation: Correct result.
    """
    torch.use_deterministic_algorithms(True)
    context.set_context(mode=mode)
    if dtype == mstype.float16:
        pttype = torch.float16
    elif dtype == mstype.bfloat16:
        pttype = torch.bfloat16
    B = 1
    N1 = 16
    N2 = 2
    S1 = 4096
    S2 = 4096
    D = 128
    seed = 2
    head_num = N1
    padding_mask =None
    scale_value = 1.0
    keep_prob = 1.0
    pre_tokens = 65536
    next_tokens = 65536
    inner_precise = 0
    sparse_mode = 0
    query, key, value, real_shift, attn_mask, prefix ,dx = generate_inputs(B, N1, N2, S1, S2, D, input_layout, dtype, pre_tokens, next_tokens, False)
    ms_query = Tensor(query, dtype=dtype)
    ms_key = Tensor(key, dtype=dtype)
    ms_value = Tensor(value, dtype=dtype)
    ms_attn_mask = Tensor(attn_mask, dtype=mstype.uint8)
    ms_dx = Tensor(dx, dtype=dtype)
    pt_query = torch.from_numpy(query).to(pttype).npu()
    pt_key = torch.from_numpy(key).to(pttype).npu()
    pt_value = torch.from_numpy(value).to(pttype).npu()
    pt_attn_mask = torch.from_numpy(attn_mask).to(torch.uint8).npu()
    pt_dx = torch.from_numpy(dx).to(pttype).npu()
    pt_query.requires_grad = True
    pt_key.requires_grad = True
    pt_value.requires_grad = True
    drop_mask = None

    torch.npu.manual_seed(seed)
    expect = torch_npu.npu_fusion_attention(pt_query, pt_key, pt_value, head_num, pse=real_shift, padding_mask=padding_mask, atten_mask=pt_attn_mask,
                                            scale=scale_value, keep_prob=keep_prob, input_layout=input_layout, pre_tockens=pre_tokens,
                                            next_tockens=next_tokens, inner_precise=inner_precise, prefix=prefix, sparse_mode=sparse_mode)
    expect=expect[0]
    expect.backward(pt_dx)
    query_grad, key_grad, value_grad = pt_query.grad.detach().cpu().to(torch.float16).numpy(), pt_key.grad.detach().cpu().to(torch.float16).numpy(), pt_value.grad.detach().cpu().to(torch.float16).numpy()

    jitconfig = JitConfig(jit_level="O0")
    flash_attention_score_forward_func = FlashAttentionScore()
    flash_attention_score_forward_func.set_jit_config(jitconfig)

    actual_output = flash_attention_score_forward_func(ms_query, ms_key, ms_value, head_num, real_shift, drop_mask, padding_mask, ms_attn_mask, prefix,
                                                        None, None, keep_prob, input_layout, pre_tokens, next_tokens, scale_value, inner_precise,
                                                        sparse_mode)

    flash_attention_score_backward = Grad(flash_attention_score_forward_func)
    flash_attention_score_backward.set_jit_config(jitconfig)

    actual_grad = flash_attention_score_backward(ms_query, ms_key, ms_value, head_num, real_shift,drop_mask, padding_mask, ms_attn_mask, prefix, \
                                            None, None, keep_prob, input_layout, pre_tokens, next_tokens, scale_value, inner_precise,\
                                            sparse_mode, ms_dx)
    expect = expect.detach().cpu().to(torch.float16).numpy()

    np.testing.assert_allclose(actual_output.astype(mstype.float16).asnumpy(), expect, rtol=1e-7)
    np.testing.assert_allclose(actual_grad[0].astype(mstype.float16).asnumpy(), query_grad, rtol=1e-7)
    np.testing.assert_allclose(actual_grad[1].astype(mstype.float16).asnumpy(), key_grad, rtol=1e-7)
    np.testing.assert_allclose(actual_grad[2].astype(mstype.float16).asnumpy(), value_grad, rtol=1e-7)
