#  Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.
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
import math
from tests.st.utils import test_utils
import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import mutable
from mindspore.common.api import jit
from mindspore.common import dtype as mstype
from mindspore.ops.function.nn_func import fused_infer_attention_score


class FusedInferAttentionScoreFunc(nn.Cell):
    def __init__(self, num_heads, input_layout, scale_value, num_key_value_heads):
        super().__init__()
        self.num_heads = num_heads
        self.input_layout = input_layout
        self.scale_value = scale_value
        self.num_key_value_heads = num_key_value_heads
        self.fias = fused_infer_attention_score

    @jit
    def construct(self, query, key, value, pse_shift, attn_mask, actual_seq_lengths, actual_seq_lengths_kv,
                  dequant_scale1, quant_scale1, dequant_scale2, quant_scale2, quant_offset2, antiquant_scale,
                  antiquant_offset, block_table, query_padding_size, kv_padding_size):
        out = self.fias(query, key, value, pse_shift, attn_mask, actual_seq_lengths, actual_seq_lengths_kv,
                        dequant_scale1, quant_scale1, dequant_scale2, quant_scale2, quant_offset2, antiquant_scale,
                        antiquant_offset, block_table, query_padding_size, kv_padding_size, num_heads=self.num_heads, scale=self.scale_value, input_layout=self.input_layout, num_key_value_heads=self.num_key_value_heads)
        return out


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_fused_infer_attention_score_bsh_fwd(context_mode):
    """
    Feature: Test functional ifa operator.
    Description: bsh mode for ifa test.
    Expectation: Assert result compare with expect value.
    """
    ms.context.set_context(mode=context_mode)
    os.environ['GRAPH_OP_RUN'] = "1"
    B, N, S, D = 1, 5, 32, 32
    H = N * D

    query = Tensor(np.ones([B, S, H]), dtype=mstype.float16)
    key = [Tensor(np.ones([B, S, H]), dtype=mstype.float16)]
    value = [Tensor(np.ones([B, S, H]), dtype=mstype.float16)]
    pse_shift = Tensor(np.ones([B, N, S, S]), dtype=mstype.float16)
    attn_mask = Tensor(np.ones([B, S, S]), dtype=mstype.uint8)

    scale_value = 1 / math.sqrt(D)
    input_layout = "BSH"
    num_key_value_heads = N

    net = FusedInferAttentionScoreFunc(N, input_layout, scale_value, num_key_value_heads)

    fias_result = net(query, key, value, pse_shift, attn_mask, None, None, None, None, None, None,
                      None, None, None, None, None, None)
    assert fias_result.shape == (B, S, H)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_fused_infer_attention_score_bnsd_fwd(context_mode):
    """
    Feature: Test functional ifa operator.
    Description: bnsd mode for ifa test.
    Expectation: Assert result compare with expect value.
    """
    ms.context.set_context(mode=context_mode)
    os.environ['GRAPH_OP_RUN'] = "1"
    B, N, S, D = 4, 6, 32, 32

    query = Tensor(np.ones([B, N, 1, D]), dtype=mstype.float16)
    key = [Tensor(np.ones([B, N, S, D]), dtype=mstype.float16)]
    value = [Tensor(np.ones([B, N, S, D]), dtype=mstype.float16)]
    attn_mask = Tensor(np.ones([B, S, S]), dtype=mstype.uint8)

    scale_value = 1 / math.sqrt(D)
    input_layout = "BNSD"
    num_key_value_heads = N

    net = FusedInferAttentionScoreFunc(N, input_layout, scale_value, num_key_value_heads)

    fias_result = net(query, key, value, None, attn_mask, None, None, None, None, None, None,
                      None, None, None, None, None, None)
    assert fias_result.shape == (B, N, 1, D)
