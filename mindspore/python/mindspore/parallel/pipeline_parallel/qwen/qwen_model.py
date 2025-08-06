from mindspore import nn
from mindspore.mint.nn import Embedding, LayerNorm, Linear

from qwen_layer import TransformerBlock

class QwenModel(nn.Cell):
    def __init__(self, num_hidden_layers, vocab_size, hidden_size, intermediate_size, num_attention_heads):
        super().__init__()
        self.embed = Embedding(vocab_size, hidden_size)
        self.blocks = nn.CellList([TransformerBlock(hidden_size, intermediate_size, num_attention_heads) for _ in range(num_hidden_layers)])
        self.ln_f = nn.LayerNorm((hidden_size,))

    def construct(self, input_ids, mask=None):
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x, mask)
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
        logits = self.lm_head(hidden)
        return logits