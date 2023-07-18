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
from mindspore import Tensor
import mindspore.context as context
from mindspore.common import dtype as mstype
import mindspore.ops as P
import mindspore.nn as nn
from mindspore.ops.composite import GradOperation


class FlashAttentionScoreCell(nn.Cell):
    def __init__(self, head_num):
        super(FlashAttentionScoreCell, self).__init__()
        self.fa_op = P.FlashAttentionScore(head_num=head_num)

    def construct(self, query, key, value, real_shift, drop_mask, padding_mask, atten_mask):
        return self.fa_op(query, key, value, real_shift, drop_mask, padding_mask, atten_mask)


class Grad(nn.Cell):
    def __init__(self, network):
        super().__init__()
        self.grad = GradOperation(get_all=True, sens_param=False)
        self.network = network

    def construct(self, *inputs):
        gout = self.grad(self.network)(*inputs)
        return gout


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_flash_attention_score_fwd():
    """
    Feature: test FlashAttentionScore forward in Graph modes.
    Description: test case for FlashAttentionScore.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    B = 1
    S = 1024
    H = 2048
    N = 16
    D = H // N
    query = Tensor(np.ones((B, S, H), dtype=np.float16))
    key = Tensor(np.ones((B, S, H), dtype=np.float16))
    value = Tensor(np.ones((B, S, H), dtype=np.float16))
    real_shift = Tensor(np.ones((B, N, S, D), dtype=np.float16))
    drop_mask = Tensor(np.ones((B, N, S, S // 8), dtype=np.uint8))
    padding_mask = Tensor(np.ones((B, N, S, S), dtype=np.float16))
    atten_mask = Tensor(np.ones((1, 1, S, S), dtype=np.float16))
    net = FlashAttentionScoreCell(N)
    softmax_max, softmax_sum, softmax_out, attention_out = net(
        query, key, value, real_shift, drop_mask, padding_mask, atten_mask)
    assert softmax_max.shape == (B, N, S, 16)
    assert softmax_sum.shape == (B, N, S, 16)
    assert softmax_out.shape == (B, N, S, S)
    assert attention_out.shape == (B, S, H)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_flash_attention_score_fwd_bwd():
    """
    Feature: test FlashAttentionScore forward and backward in Graph modes.
    Description: test case for FlashAttentionScore and FlashAttentionScoreGrad.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    B = 1
    S = 1024
    H = 2048
    N = 16
    D = H // N
    query = Tensor(np.ones((B, S, H), dtype=np.float16))
    key = Tensor(np.ones((B, S, H), dtype=np.float16))
    value = Tensor(np.ones((B, S, H), dtype=np.float16))
    real_shift = Tensor(np.ones((B, N, S, D), dtype=np.float16))
    drop_mask = Tensor(np.ones((B, N, S, S // 8), dtype=np.uint8))
    padding_mask = Tensor(np.ones((B, N, S, S), dtype=np.float16))
    atten_mask = Tensor(np.ones((1, 1, S, S), dtype=np.float16))
    net_with_grad = Grad(FlashAttentionScoreCell(N))

    dq, dk, dv, dpse, _, _, _ = net_with_grad(query, key, value, real_shift, drop_mask, padding_mask, atten_mask)
    assert dq.shape == (B, S, H)
    assert dk.shape == (B, S, H)
    assert dv.shape == (B, S, H)
    assert dpse.shape == (B, N, S, D)

