from mindspore import nn, Tensor, mint
from mindspore.mint.nn import Linear, SiLU, Softmax, LayerNorm
from mindspore.common import dtype as mstype

from qwen.qwen_transformer import QwenAttention


class QwenMLP(nn.Cell):
    def __init__(self, hidden_size, intermediate_size, compute_dtype=mstype.float16):
        super().__init__()
        self.compute_dtype = compute_dtype
        self.w1 = Linear(hidden_size, intermediate_size, dtype=compute_dtype)
        self.w2 = Linear(intermediate_size, hidden_size, dtype=compute_dtype)
        self.w3 = Linear(hidden_size, intermediate_size, dtype=compute_dtype)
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
        input_x = self.ln1(x)
        h = self.attn(input_x, mask)
        h = input_x + h
        ffn_norm = self.ln2(h)
        ffn_out = self.mlp(ffn_norm)
        h = h + ffn_out
        return h

