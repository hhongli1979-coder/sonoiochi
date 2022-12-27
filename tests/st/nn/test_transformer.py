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

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, ops
from mindspore.nn.layer.transformer import MultiheadAttention, TransformerEncoderLayer, \
    TransformerEncoder


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32])
def test_multihead_attention_pynative(dtype):
    """
    Feature: MultiheadAttention
    Description: Verify the result of AMultiheadAttentionvgPool3d
    Expectation: success
    """
    embed_dim = 128
    num_heads = 8
    sl = 10
    bs = 8
    model = MultiheadAttention(embed_dim, num_heads).to_float(dtype)
    q = Tensor(np.random.randn(sl, bs, embed_dim), dtype)
    k = Tensor(np.random.randn(sl, bs, embed_dim), dtype)
    v = Tensor(np.random.randn(sl, bs, embed_dim), dtype)
    out = model(q, k, v)
    assert q.shape == out[0].shape


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('training', [True, False])
def test_transformerencoder_square_input(training):
    """
    Feature: TransformerEncoder
    Description: Test for edge cases when input of shape (batch size, sequence length, embedding dimension) has
    batch size == sequence length
    Expectation: success
    """
    model = TransformerEncoder(
        TransformerEncoderLayer(d_model=4, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True),
        num_layers=2)

    # set constant weights of the model
    for _, p in model.parameters_and_names():
        x = p.data
        sz = x.view(-1).shape[0]
        shape = x.shape
        x = ops.cos(ops.arange(0, sz).astype(ms.float32).view(shape))
        p.set_data(x)

    if training:
        model = model.set_train()
    else:
        model = model.set_train(False)
    x = ops.arange(0, 16).reshape(2, 2, 4).astype(ms.float32)
    src_mask = Tensor([[0, 1], [0, 0]]).to(ms.bool_)

    result = model(x, mask=src_mask)

    ref_output = Tensor([[[2.420306205749512, 0.017629241570830, -0.607857942581177, -0.085519507527351]
                          [2.420306205749512, 0.017629241570830, -0.607857942581177, -0.085519507527351]],
                         [[2.419836044311523, 0.017548924311996, -0.608187675476074, -0.085347734391689],
                          [2.419836044311523, 0.017548924311996, -0.608187675476074, -0.085347734391689]]]
                        , ms.float32)
    assert tuple(result.shape) == tuple(ref_output.shape)
    np.allclose(result.asnumpy(), ref_output.asnumpy(), rtol=1e-7, atol=1e-5)
