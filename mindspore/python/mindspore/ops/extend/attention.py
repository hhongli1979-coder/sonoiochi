# Copyright 2023 Huawei Technologies Co., Ltd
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


"""

Attention Operators with better performance

"""

from typing import Any
import mindspore as ms
from mindspore.common import Tensor
from mindspore import ops
from mindspore.ops.auto_generate import gen_pyboost_func as AG


class AttnProcessor:
    def __init__(self):
        self.reshape_op =  AG.reshape
        self.cast_adapter = True
        
    def linear(self, input, weight, bias=None):
        return AG.linear(input, weight, bias)
    
    def batch_to_head_dim(self, tensor, heads, shape):
        batch_size, seq_len, dim = shape
        tensor = tensor.reshape(batch_size // heads, heads, seq_len, dim)
        tensor = tensor.permute(0, 2, 1, 3).reshape(batch_size // heads, seq_len, dim * heads)
        return tensor
    
    def head_to_batch_dim(self, tensor, heads, shape, out_dim=3):
        batch_size, seq_len, dim = shape
        tensor = tensor.reshape(batch_size, seq_len, heads, dim // heads)
        tensor = tensor.permute(0, 2, 1, 3)
        
        if out_dim == 3:
            tensor = tensor.reshape(batch_size * heads, seq_len, dim // heads)
            
        return tensor
    
    def get_attention_scores(self, attn, query, key, dtype, shape, mask=None):
        # dtype = query.dtype
        
        baddbmm_dtype = dtype
        
        if attn.upcast_attention:
            query = query.float()
            key = key.float()
            baddbmm_dtype = ms.float32
            
        if mask is None:
            # baddbmm_input = ops.zeros((query.shape[0], query.shape[1], key.shape[1]), dtype=query.dtype)
            baddbmm_input = ops.zeros(shape, dtype=baddbmm_dtype)
            beta = 0.0
            
        attention_scores = AG.baddbmm(baddbmm_input, query, key.transpose((0, 2, 1)), beta=beta, alpha=attn.scale)
        del baddbmm_input
        
        if attn.upcast_softmax:
            attention_scores = attention_scores.float()
            
        attention_probs = ops.softmax(attention_scores)
        del attention_scores
        
        attention_probs = attention_probs.to(dtype)
        
        return attention_probs
    
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        if self.cast_adapter:
            from msadapter.pytorch.tensor import cast_to_ms_tensor
            hidden_states = cast_to_ms_tensor(hidden_states)
            
        input_shape = hidden_states.shape
        input_ndim = len(input_shape)
        residual = hidden_states
        dtype = hidden_states.dtype
        
        if input_ndim == 4:
            batch_size, channel, height, width = input_shape
            hidden_states = hidden_states.reshape(batch_size, channel, height * width).transpose((0, 2, 1))
            
        batch_size, sequence_length, _ = hidden_states.shape
        head_size = attn.heads
        
        query = self.linear(hidden_states, attn.to_q.weight, attn.to_q.bias)
        
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
            
        key = self.linear(encoder_hidden_states, attn.to_k.weight, attn.to_k.bias)
        value = self.linear(encoder_hidden_states, attn.to_v.weight, attn.to_v.bias)
        
        qk_shape = (batch_size * head_size, sequence_length, encoder_hidden_states.shape[1])
        
        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)
        
        attention_probs = self.get_attention_scores(attn, query, key, dtype, qk_shape)
        hidden_states = ops.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        
        hidden_states = self.linear(hidden_states, attn.to_out[0].weight, attn.to_out[0].bias)
        
        # one dropout op not in here for inference
        
        if input_ndim == 4:
            hidden_states = hidden_states.transpose((0, 2, 1)).reshape(batch_size, channel, height, width)
            
        if attn.residual_connection:
            hidden_states = hidden_states + residual
            
        hidden_states = hidden_states / attn.rescale_output_factor
        
        if self.cast_adapter:
            from msadapter.pytorch.tensor import cast_to_adapter_tensor
            hidden_states = cast_to_adapter_tensor(hidden_states)
        
        return hidden_states
        