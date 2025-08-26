import math

import numpy as np

from mindspore import nn, Tensor, mint
from mindspore.mint.nn import Linear, SiLU
from mindspore.common import dtype as mstype



def build_rope_cache(seq_len, dim, theta=10000.0):
    position = np.arange(seq_len, dtype=np.float32)
    dim = np.arange(0, dim, 2, dtype=np.float32)
    freqs = 1.0 / (theta ** (dim / dim.shape[-1]))
    freqs = np.outer(position, freqs)
    emb = np.concatenate([np.cos(freqs), np.sin(freqs)], axis=-1)
    return Tensor(emb, dtype=mstype.float32)

class QwenAttention(nn.Cell):
    def __init__(self, num_attention_heads, hidden_size, max_position_embeddings: int = 100000, compute_dtype=mstype.float16):
        super().__init__()
        self.num_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.scale = 1 / math.sqrt(self.head_dim)
        self.compute_dtype = compute_dtype

        self.q_proj = Linear(hidden_size, hidden_size, dtype=compute_dtype)
        self.k_proj = Linear(hidden_size, hidden_size, dtype=compute_dtype)
        self.v_proj = Linear(hidden_size, hidden_size, dtype=compute_dtype)
        self.out_proj = Linear(hidden_size, hidden_size, dtype=compute_dtype)

        self.rope_cache = build_rope_cache(max_position_embeddings, self.head_dim)

    def transpose_for_scores(self, x):
        bs, seq_len, hidden_size = x.shape
        x = mint.reshape(x, (bs, seq_len, self.num_heads, self.head_dim))
        return x.transpose(0, 2, 1, 3)

    def construct(self, x, mask=None):
        bs, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = self.transpose_for_scores(q)
        k = self.transpose_for_scores(k)
        v = self.transpose_for_scores(v)

        # rope = self.rope_cache[:seq_len]
        # q1, q2 = mint.split(q, axis=-1, output_num=2)
        # k1, k2 = mint.split(k, axis=-1, output_num=2)
        # cos, sin = mint.split(rope, axis=-1, output_num=2)
        # cos = cos[None, None, :, :]
        # sin = sin[None, None, :, :]
        # q = mint.concat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], axis=-1)
        # k = mint.concat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], axis=-1)

        attn_scores = mint.matmul(q, k.transpose(0, 1, 3, 2)) * self.scale
        if mask is not None:
            attn_scores += (mask * -1e9)
        attn_probs = mint.softmax(attn_scores, dim=-1)

        attn_output = mint.matmul(attn_probs, v)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(bs, seq_len, -1)
        return self.out_proj(attn_output)