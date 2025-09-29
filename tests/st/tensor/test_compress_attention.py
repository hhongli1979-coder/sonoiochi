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
"""Test compress_attention operator."""

import numpy as np
import pytest
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, context
from mindspore.mint.nn import functional as F


class CompressAttentionNet(nn.Cell):
    def __init__(self, scale_factor=1.0, compress_ratio=0.5, head_num=8, seq_len=512, hidden_size=768):
        super(CompressAttentionNet, self).__init__()
        self.scale_factor = scale_factor
        self.compress_ratio = compress_ratio
        self.head_num = head_num
        self.seq_len = seq_len
        self.hidden_size = hidden_size

    def construct(self, query, key, value):
        return F.compress_attention(
            query, key, value,
            self.scale_factor, self.compress_ratio,
            self.head_num, self.seq_len, self.hidden_size
        )


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_compress_attention_basic():
    """Test basic compress_attention functionality."""
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    batch_size = 2
    head_num = 8
    seq_len = 512
    hidden_size = 768
    
    # 创建输入张量
    query = Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
    key = Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
    value = Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
    
    # 创建网络
    net = CompressAttentionNet()
    
    # 执行前向传播
    compressed_query, compressed_key, compressed_value = net(query, key, value)
    
    # 验证输出形状
    assert compressed_query.shape == query.shape
    assert compressed_key.shape == key.shape
    assert compressed_value.shape == value.shape
    
    # 验证输出类型
    assert isinstance(compressed_query, Tensor)
    assert isinstance(compressed_key, Tensor)
    assert isinstance(compressed_value, Tensor)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_compress_attention_different_ratios():
    """Test compress_attention with different compression ratios."""
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    batch_size = 1
    head_num = 4
    seq_len = 256
    hidden_size = 384
    
    query = Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
    key = Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
    value = Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
    
    # 测试不同的压缩比例
    for compress_ratio in [0.1, 0.3, 0.5, 0.7, 0.9]:
        net = CompressAttentionNet(compress_ratio=compress_ratio)
        compressed_query, compressed_key, compressed_value = net(query, key, value)
        
        assert compressed_query.shape == query.shape
        assert compressed_key.shape == key.shape
        assert compressed_value.shape == value.shape


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_compress_attention_gradient():
    """Test compress_attention gradient computation."""
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    batch_size = 1
    head_num = 2
    seq_len = 128
    hidden_size = 192
    
    query = Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
    key = Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
    value = Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
    
    net = CompressAttentionNet()
    
    # 测试梯度计算
    def forward_fn(query, key, value):
        compressed_query, compressed_key, compressed_value = net(query, key, value)
        return compressed_query.sum() + compressed_key.sum() + compressed_value.sum()
    
    grad_fn = ms.grad(forward_fn)
    grad_query, grad_key, grad_value = grad_fn(query, key, value)
    
    # 验证梯度形状
    assert grad_query.shape == query.shape
    assert grad_key.shape == key.shape
    assert grad_value.shape == value.shape


if __name__ == "__main__":
    test_compress_attention_basic()
    test_compress_attention_different_ratios()
    test_compress_attention_gradient()
    print("All tests passed!")
