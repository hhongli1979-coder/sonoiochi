import math

import numpy as np

from mindspore import nn, Tensor, mint
from mindspore.mint.nn import Linear, SiLU, Softmax, LayerNorm
from mindspore.common import dtype as mstype

from mindspore.python.mindspore.parallel.pipeline_parallel.qwen.qwen_transformer import QwenAttention


class QwenMLP(nn.Cell):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.w1 = Linear(hidden_size, intermediate_size)
        self.w2 = Linear(intermediate_size, hidden_size)
        self.w3 = Linear(hidden_size, intermediate_size)
        self.silu = SiLU(inplace=False)

    def construct(self, x):
        gate = self.silu(self.w1(x))
        hidden = self.w3(x)
        hidden = mint.mul(gate, hidden)
        out = self.w2(hidden)
        return out

class TransformerBlock(nn.Cell):
    def __init__(self, hidden_size, intermediate_size, num_attention_heads):
        super().__init__()
        self.ln1 = LayerNorm((hidden_size,))
        self.attn = QwenAttention(num_attention_heads, intermediate_size)
        self.ln2 = LayerNorm((hidden_size,))
        self.mlp = QwenMLP(hidden_size, intermediate_size)

    def construct(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.mlp(self.ln2(x))
        return x

