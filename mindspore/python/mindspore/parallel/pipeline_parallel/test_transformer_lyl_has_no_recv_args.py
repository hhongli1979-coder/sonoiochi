import os
import numpy as np
import mindspore as ms
from abc import ABC, abstractmethod

from mindspore import nn, Parameter, Tensor, ops, lazy_inline, mint
from mindspore.python.mindspore.communication.management import get_group_size

from schedules import Gpipe
from stages import PipelineStage, _RecvInfoMeta

from mindspore.mint.nn import Linear, Embedding, CrossEntropyLoss

from qwen.qwen_model import QwenLM
from qwen.qwen_config import ModelArgs

from mindspore.communication.management import init, get_rank

global stage_index, rank_id
def test_transformer_case():
    init("hccl")
    model_config = ModelArgs()
    model_config.num_stages = 4
    model_config.num_attention_heads = 8
    model_config.compute_dtype = ms.float16

    # layer config
    rank_id = get_rank()
    recv_info_list = []
    grad_recv_info_list = []

    device_num = get_group_size()
    device_num_per_stage = device_num // model_config.num_stages
    stage_index = rank_id // device_num_per_stage

    if stage_index == 0:
        # for forward
        recv_info = _RecvInfoMeta(recv_shape=[2, 32, 64], recv_dtype=ms.float16)
        recv_info_list.append(recv_info)
        # for backward
        grad_recv_info = _RecvInfoMeta(recv_shape=[2, 32, 64], recv_dtype=ms.float16)
        grad_recv_info_list.append(grad_recv_info)
    elif stage_index == model_config.num_stages -1:
        # for forward
        recv_info = _RecvInfoMeta(recv_shape=[2, 32, 64], recv_dtype=ms.float16)
        recv_info_list.append(recv_info)
        # for backward
        grad_recv_info = _RecvInfoMeta(recv_shape=[2, 32, 256], recv_dtype=ms.float16)
        grad_recv_info_list.append(grad_recv_info)
    else:
        recv_info = _RecvInfoMeta(recv_shape=[2, 32, 64], recv_dtype=ms.float16)
        recv_info_list.append(recv_info)
        # for backward
        grad_recv_info = _RecvInfoMeta(recv_shape=[2, 32, 64], recv_dtype=ms.float16)
        grad_recv_info_list.append(grad_recv_info)

    model_config.stage_idx = stage_index
    # parameter
    stage_kwargs = {
        'stage_num' : model_config.num_stages,
        'chunk_num' : 1,
        'group_list': [0, 1, 2, 3],
        'stage_input_info': recv_info_list,
        'stage_output_info': grad_recv_info_list
    }

    micro_batch_num = 4
    model = QwenLM(model_config)
    stage_index = rank_id
    # build pipeline_stage
    pipeline_stage = PipelineStage(model, stage_index, **stage_kwargs)
    input_ids = Tensor(np.ones((8, 32)), dtype=ms.int32) # (b, s)
    targets = Tensor(np.random.randint(0, model_config.vocab_size, (8, 32)), dtype=ms.int32)
    stage_info = Tensor(np.ones((8, 32)) * stage_index, dtype=ms.int32)

    # loss_fn
    def loss_fn(outputs, targets):
        loss_fn = CrossEntropyLoss()
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        outputs = mint.reshape(outputs, (-1, model_config.vocab_size))
        targets = mint.reshape(targets, (-1,))
        return loss_fn(outputs, targets)

    cur_mode = ms.context.get_context("mode")
    print(f'ms current mode is {cur_mode}, and pynative_mode is {ms.context.PYNATIVE_MODE}')

    gpipe = Gpipe(pipeline_stage, micro_batch_num, loss_fn=loss_fn)
    losses = []
    output = None
    if stage_index == 0:
        output = gpipe.step(stage_info, input_ids)
    elif stage_index == model_config.num_stages - 1:
        output = gpipe.step(stage_info, target=targets, losses=losses)
    else:
        gpipe.step(stage_info)

    if output is not None:
        print(f'output is {output}', flush=True)
    print(f'losses is {losses}', flush=True)

if __name__ == '__main__':
    test_transformer_case()