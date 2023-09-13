# Copyright 2022 Huawei Technologies Co., Ltd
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
import numpy as np
import mindspore
from mindspore import Tensor
import mindspore.context as context
import mindspore.ops as P
import mindspore.nn as nn


class PromptFlashAttention(nn.Cell):
    def __init__(self, num_heads, input_layout):
        super(PromptFlashAttention, self).__init__()
        self.fa_op = P.PromptFlashAttention(num_heads=int(num_heads), input_layout=input_layout)
        self.actual_seq_lengths = None

    def construct(self, query, key, value, attn_mask, padding_mask):
        return self.fa_op(query, key, value, attn_mask, padding_mask, self.actual_seq_lengths)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_prompt_flash_attention_fwd():
    """
    Feature: test PromptFlashAttention forward in Graph modes.
    Description: test case for PromptFlashAttention.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    B = 2
    S = 4096
    D = 64
    N = 15
    query = Tensor(np.ones((B, S, D * N), dtype=np.float16))
    key = Tensor(np.ones((B, S, D * N), dtype=np.float16))
    value = Tensor(np.ones((B, S, D * N), dtype=np.float16))
    attn_mask = Tensor(np.ones((B, 1, S, S), dtype=np.float16))
    padding_mask = Tensor(np.ones((B, 1, S, S), dtype=np.float16))
    net = PromptFlashAttention(N, 'BSH')
    attention_out = net(query, key, value, attn_mask, padding_mask)
    assert attention_out[0].shape == (B, S, D * N)
