import mindspore.ops.functional as F
import math
import numpy as np
import mindspore as ms

from dataclasses import dataclass

from mindspore import nn, Parameter, Tensor, mint
from mindspore.mint.nn import Linear, SiLU, Softmax, LayerNorm, Embedding, LayerNorm, Linear, CrossEntropyLoss
from mindspore.common import dtype as mstype

from mindspore.python.mindspore.communication.management import get_group_size
from mindspore.python.mindspore.parallel.mpmd.pipeline_parallel import ScheduleGPipe, Schedule1F1B, PipelineStage, P2PInfo
from mindspore.communication.management import init, get_rank

@dataclass
class ModelArgs:
    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 64
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    seq_length: int = 32
    stage_idx: int = 0
    num_stages: int = 2

class MockMLP(nn.Cell):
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
        self.attn = MockAttention(num_attention_heads, intermediate_size)
        self.ln2 = LayerNorm((hidden_size,))
        self.mlp = MockMLP(hidden_size, intermediate_size)

    def construct(self, x, mask=None):
        input_x = self.ln1(x)
        h = self.attn(input_x, mask)
        h = input_x + h
        ffn_norm = self.ln2(h)
        ffn_out = self.mlp(ffn_norm)
        h = h + ffn_out
        return h



class MockModel(nn.Cell):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.vocab_size = config.vocab_size
        self.compute_dtype = config.compute_dtype
        self.hidden_size = config.hidden_size
        self.tok_embedding = Embedding(self.vocab_size, self.hidden_size)

        self.layers = nn.CellDict()
        division = config.num_hidden_layers // config.num_stages
        residual = config.num_hidden_layers % config.num_stages
        layer_per_stage = [
            division + 1 if stage < residual else division for stage in range(config.num_stages)
        ]
        self.ln_f = nn.LayerNorm((self.hidden_size,))

    def construct(self, input_ids, mask=None):
        x = self.tok_embedding(input_ids) if self.tok_embedding is not None else input_ids
        for layer in self.layers.values():
            x = layer(x, mask)
        return self.ln_f(x)


class MockLM(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = MockModel(config.num_hidden_layers, config.vocab_size, config.hidden_size,
                               config.intermediate_size, config.num_attention_heads)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, has_bias=False)

    def construct(self, input_ids, mask=None):
        hidden = self.model(input_ids, mask)
        logits = self.lm_head(hidden) if self.lm_head is not None else hidden
        return logits

class MockAttention(nn.Cell):
    def __init__(self, num_attention_heads, hidden_size, compute_dtype=mstype.float16):
        super().__init__()
        self.num_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.scale = 1 / math.sqrt(self.head_dim)
        self.compute_dtype = compute_dtype

        self.q_proj = Linear(hidden_size, hidden_size, dtype=compute_dtype)
        self.k_proj = Linear(hidden_size, hidden_size, dtype=compute_dtype)
        self.v_proj = Linear(hidden_size, hidden_size, dtype=compute_dtype)
        self.out_proj = Linear(hidden_size, hidden_size, dtype=compute_dtype)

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

        attn_scores = mint.matmul(q, k.transpose(0, 1, 3, 2)) * self.scale
        if mask is not None:
            attn_scores += (mask * -1e9)
        attn_probs = mint.softmax(attn_scores, dim=-1)

        attn_output = mint.matmul(attn_probs, v)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(bs, seq_len, -1)
        return self.out_proj(attn_output)


global stage_index, rank_id
def test_transformer_with_1f1b():
    init("hccl")
    model_config = ModelArgs()
    model_config.num_stages = 4
    model_config.num_attention_heads = 8
    model_config.compute_dtype = ms.float16

    # layer config
    rank_id = get_rank()
    recv_info_list = []
    send_info_list = []

    device_num = get_group_size()
    device_num_per_stage = device_num // model_config.num_stages
    stage_index = rank_id // device_num_per_stage

    if stage_index == 0:
        send_info = P2PInfo(shape=[2, 32, 64], dtype=ms.float16)
        send_info_list.append(send_info)
    elif stage_index == model_config.num_stages -1:
        # for forward recv
        recv_info = P2PInfo(shape=[2, 32, 64], dtype=ms.float16)
        recv_info_list.append(recv_info)
    else:
        # for forward recv
        recv_info = P2PInfo(shape=[2, 32, 64], dtype=ms.float16)
        recv_info_list.append(recv_info)
        # for forward send
        send_info = P2PInfo(shape=[2, 32, 64], dtype=ms.float16)
        send_info_list.append(send_info)

    model_config.stage_idx = stage_index
    # parameter
    stage_kwargs = {
        'stage_num' : model_config.num_stages,
        'recv_info': recv_info_list,
        'send_info': send_info_list
    }

    micro_batch_num = 8
    model = MockLM(model_config)
    stage_index = rank_id
    # build pipeline_stage
    pipeline_stage = PipelineStage(model, stage_index, **stage_kwargs)
    input_ids = Tensor(np.ones((8, 32)), dtype=ms.int32) # (b, s)
    targets = Tensor(np.ones((8, 32)), dtype=ms.int32)

    # loss_fn
    def loss_fn(outputs, targets):
        loss_fn = CrossEntropyLoss()
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        outputs = mint.reshape(outputs, (-1, model_config.vocab_size))
        targets = mint.reshape(targets, (-1,))
        return loss_fn(outputs, targets)

    gpipe = Schedule1F1B(pipeline_stage, micro_batch_num)
    output = None
    if stage_index == 0:
        output = gpipe.run(input_ids)
    elif stage_index == model_config.num_stages - 1:
        output = gpipe.run()
    else:
        gpipe.run()

    if output is not None:
        print(f'output is {output}', flush=True)