from mindspore import nn
from mindspore.mint.nn import Embedding, LayerNorm, Linear

from qwen.qwen_layer import TransformerBlock
from qwen.qwen_config import ModelArgs

import mindspore.ops.functional as F
class QwenModel(nn.Cell):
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


class QwenLM(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = QwenModel(config.num_hidden_layers, config.vocab_size, config.hidden_size,
                               config.intermediate_size, config.num_attention_heads)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, has_bias=False)

    def construct(self, input_ids, mask=None):
        hidden = self.model(input_ids, mask)
        logits = self.lm_head(hidden) if self.lm_head is not None else hidden
        return logits