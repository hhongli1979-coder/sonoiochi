# Copyright 2022 Huawei Technologies Co., Ltd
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
""" test shared embedding """
import numpy as np

import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset as ds
from mindspore import Model
from mindspore.train import DynamicLossScaleManager
from mindspore.nn.transformer import VocabEmbedding, EmbeddingOpParallelConfig
from mindspore.nn.wrap.cell_wrapper import _VirtualDatasetCell, MicroBatchInterleaved, PipelineCell
from mindspore.nn.optim import AdamWeightDecay
from mindspore.ops import operations as P
from mindspore import context


class EmbeddingLayer(nn.Cell):
    r"""Embedding layer"""
    def __init__(self, vocab_size, hidden_size, parallel_config):
        super(EmbeddingLayer, self).__init__()
        self.word_embedding = VocabEmbedding(vocab_size=vocab_size,
                                             embedding_size=hidden_size,
                                             parallel_config=parallel_config)
        self.position_embedding = VocabEmbedding(vocab_size=vocab_size,
                                                 embedding_size=hidden_size,
                                                 parallel_config=parallel_config)
        self.add = P.Add().shard(
            ((parallel_config.data_parallel, 1, 1), (parallel_config.data_parallel, 1, 1)))

    def construct(self, input_ids, input_position):
        word_embedding, word_table = self.word_embedding(input_ids)
        position_embedding, _ = self.position_embedding(input_position)
        embed = self.add(word_embedding, position_embedding)
        embed = P.Cast()(embed)
        return embed, word_table


class NetWithHead(nn.Cell):
    """Net definition"""
    def __init__(self, net, strategy1):
        super(NetWithHead, self).__init__()
        self.fc1 = P.MatMul().shard(strategy1)
        self.net = net

    def construct(self, x, y):
        x = P.Cast()(x, ms.float16)
        x, table = self.net(x, y)
        table = P.Cast()(table)
        x = self.fc1(x, table)
        return x


def get_dataset():
    inputs = np.ones([64, 48]).astype(np.float32)
    label = np.zeros([64, 16]).astype(np.float32)

    def dataset_generator():
        for _ in range(10):
            yield inputs, label

    dataset = ds.GeneratorDataset(dataset_generator, column_names=["inputs", "label"])

    return dataset


def auto_parallel_compile_net(mode, dev_num, net, micro_size=1,
                              interleaved_batch=2, stages=1, loss_scale_manager=None):
    context.set_context(mode=context.GRAPH_MODE)
    context.set_auto_parallel_context(parallel_mode=mode, device_num=dev_num, enable_parallel_optimizer=False,
                                      pipeline_stages=stages)

    net = MicroBatchInterleaved(net, interleaved_batch)
    if stages > 1:
        net = PipelineCell(net, micro_size=micro_size)
    net = _VirtualDatasetCell(net).set_comm_fusion(4)
    parameters = net.trainable_params() if stages == 1 else net.infer_param_pipeline_stage()
    optimizer = AdamWeightDecay(parameters)
    if loss_scale_manager:
        model = Model(net, optimizer=optimizer, loss_scale_manager=loss_scale_manager)
    else:
        model = Model(net, optimizer=optimizer)
    dataset = get_dataset()
    model.train(1, dataset)


def test_shared_parameter_error():
    parallel_config = EmbeddingOpParallelConfig(data_parallel=1, model_parallel=8)
    net = EmbeddingLayer(vocab_size=2000, hidden_size=64, parallel_config=parallel_config)
    net_with_head = NetWithHead(net, strategy1=(()))
    auto_parallel_compile_net("semi_auto_parallel", 32, net_with_head,
                              interleaved_batch=1, stages=1, micro_size=1,
                              loss_scale_manager=DynamicLossScaleManager())
    self.run_count_check(target_count=1, pattern=r"=16.*PARALLEL_GLOBALNORM_DIV")
    self.run_count_check(target_count=3, pattern=r"PARALLEL_GLOBALNORM")
