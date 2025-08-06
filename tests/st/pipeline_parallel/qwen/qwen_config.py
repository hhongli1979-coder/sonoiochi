__all__ = ["ModelArgs"]

from dataclasses import dataclass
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