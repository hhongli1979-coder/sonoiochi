import numpy as np
import mindspore as ms

from abc import ABC, abstractmethod

from mindspore import nn, Parameter, Tensor, ops, lazy_inline
from mindspore.mint.nn import Linear, Embedding

from schedules import Gpipe
from stages import PipelineStage, _RecvInfoMeta

from dataclasses import dataclass
@dataclass
class ModelArgs:
    vocab_size: int = 256
    hidden_size: int = 64
    n_layers: int = 8
    n_heads: int = 8
    seq_length: int = 32
    compute_dtype=ms.float16

class Transformer(nn.Cell):
    def __init__(self, model_args: ModelArgs):
        super().__init__()
        self.layers = nn.CellDict()
        self.tok_embedding = Embedding(model_args.vocab_size, model_args.hidden_size, dtype=model_args.compute_dtype)
        for layer_id in range(model_args.n_layers):
            self.layers[str(layer_id)] = TransformerDecoderLayer(model_args.seq_length, model_args.hidden_size)

        self.output = Linear(model_args.hidden_size, model_args.vocab_size, dtype=model_args.compute_dtype)

    def construct(self, input_ids):
        h = self.tok_embedding(input_ids) if self.tok_embedding else input_ids
        for layer in self.layers.values():
            h = layer(h)

        output = self.output(h) if self.output else h
        return output

class TransformerDecoderLayer(nn.Cell):
    def __init__(self, seq_length, dim: int = 64, compute_dtype = ms.float16):
        super().__init__()
        self.seq_length = seq_length
        self.compute_dtype = compute_dtype
        self.hidden_size = dim

        self.w1 = Linear(self.hidden_size, self.hidden_size, dtype=compute_dtype, bias=False)
        self.w2 = Linear(self.hidden_size, self.hidden_size, dtype=compute_dtype, bias=False)

    def construct(self, x):
        x = self.w1(x)
        x = self.w2(x)

        return x

def model_split_manual(model, stage_index, stage_kwargs: dict):
    if stage_index == 0:
        for i in range(4, 8):
            del model.layers[str(i)]
        model.output = None
    else:
        for i in range(4):
            del model.layers[str(i)]
        model.tok_embedding = None
    stage = PipelineStage(model, stage_index, **stage_kwargs)
    return stage

from mindspore.communication.management import init, get_rank
def test_transformer_case():
    init("hccl")
    model_config = ModelArgs()

    # layer config
    rank_id = get_rank()
    recv_info_list = []
    grad_recv_info_list = []

    if rank_id == 0:
        stage_input_index = 0
        # for forward
        recv_info = _RecvInfoMeta(recv_shape=[2, 32, 64], recv_dtype=ms.float16)
        recv_info_list.append(recv_info)
        # for backward
        grad_recv_info = _RecvInfoMeta(recv_shape=[2, 32, 64], recv_dtype=ms.float16)
        grad_recv_info_list.append(grad_recv_info)
    else:
        stage_input_index = 1
        # for forward
        recv_info = _RecvInfoMeta(recv_shape=[2, 32, 64], recv_dtype=ms.float16)
        recv_info_list.append(recv_info)
        # for backward
        grad_recv_info = _RecvInfoMeta(recv_shape=[2, 32, 256], recv_dtype=ms.float16)
        grad_recv_info_list.append(grad_recv_info)

    # parameter
    stage_kwargs = {
        'stage_num' : 2,
        'chunk_num' : 1,
        'group_list': [0, 1],
        'stage_input_info': recv_info_list,
        'stage_output_info': grad_recv_info_list
    }

    micro_batch_num = 4
    model = Transformer(model_config)
    stage_index = rank_id
    # build pipeline_stage
    pipeline_stage = model_split_manual(model, stage_index, stage_kwargs)
    input_ids = Tensor(np.ones((8, 32)), dtype=ms.int32) # (b, s)
    targets = Tensor(np.random.randint(0, model_config.vocab_size, (8, 32)), dtype=ms.int32)
    gpipe = Gpipe(pipeline_stage, micro_batch_num)
    output = gpipe.step(input_ids, targets)
    print(f'output is {output}', flush=True)

if __name__ == '__main__':
    test_transformer_case()