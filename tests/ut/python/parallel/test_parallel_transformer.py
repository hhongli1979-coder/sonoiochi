# Copyright 2021 Huawei Technologies Co., Ltd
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

import numpy as np

import mindspore.common.dtype as mstype
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.context import set_auto_parallel_context, ParallelMode
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.nn.parallel import TransformerEncoder, TransformerDecoder, Transformer, TransformerParallelConfig, \
    VocabEmbedding, ParallelTrainOneStepWithLossScaleCell, ParallelTrainPipelineOneStepWithLossScaleCell, \
    CrossEntropyLoss, Linear, AttentionMask, Sampler, Generator
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell
from mindspore.nn.optim import AdamWeightDecay
from mindspore.nn.wrap.cell_wrapper import _VirtualDatasetCell, PipelineCell
from mindspore.train import Model
from tests.dataset_mock import MindData
from tests.ut.python.ops.test_math_ops import VirtualLoss

grad_all = C.GradOperation(get_all=True)


class Dataset(MindData):
    def __init__(self, *inputs, length=3):
        super(Dataset, self).__init__(size=length)
        self.inputs = inputs
        self.index = 0
        self.length = length

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= self.length:
            raise StopIteration
        self.index += 1
        return self.inputs

    def reset(self):
        self.index = 0


class EvalNet(nn.Cell):
    def __init__(self, backbone, generate=False, pad_token=6, seq_length=1024):
        super(EvalNet, self).__init__(auto_prefix=False)
        self.backbone = backbone
        self.pad_token = pad_token
        self.argmax = P.Argmax()
        self.generate = generate
        self.topk = P.TopK(sorted=True).shard(((1, 1),))
        self.gather = P.GatherV2().shard(((1, 1), (1,)))
        self.log_softmax = P.LogSoftmax().shard(((1, 1, 1),))
        self.get_attention_mask = AttentionMask(seq_length)

    def construct(self, input_ids, current_index, init_reset=True, batch_valid_length=None):
        """evaluation net"""
        logits = self.backbone(input_ids, init_reset, batch_valid_length)
        index = current_index.view(1, )
        logits = self.gather(logits, index, 0)
        logits = logits.view(bs, 1, -1)
        log_probs = self.log_softmax(logits)
        return log_probs


config = TransformerParallelConfig(dp=1, mp=8, vocab_emb_dp=False)
pipeline_config = TransformerParallelConfig(dp=1, mp=8, pp=4, micro_size=4, vocab_emb_dp=False)


class NetWithLossFiveInputs(nn.Cell):
    def __init__(self, network):
        super(NetWithLossFiveInputs, self).__init__()
        self.loss = VirtualLoss()
        self.network = network

    def construct(self, x1, x2, x3, x4, x5):
        predict, _, _ = self.network(x1, x2, x3, x4, x5)
        return self.loss(predict)


def test_transformer_model():
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    net = Transformer(encoder_layers=1,
                      decoder_layers=2,
                      hidden_size=64,
                      num_heads=8,
                      ffn_hidden_size=64,
                      src_seq_length=20,
                      tgt_seq_length=20,
                      parallel_config=config)

    encoder_input_value = Tensor(np.ones((2, 20, 64)), mstype.float32)
    encoder_input_mask = Tensor(np.ones((2, 1, 20, 20)), mstype.float16)
    decoder_input_value = Tensor(np.ones((2, 10, 64)), mstype.float32)
    decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), mstype.float16)
    memory_mask = Tensor(np.ones((2, 1, 10, 20)), mstype.float16)
    net = NetWithLossFiveInputs(net)
    net = _VirtualDatasetCell(net)
    params = net.trainable_params()
    optimizer = AdamWeightDecay(params)
    dataset = Dataset(encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask,
                      memory_mask)
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=1024, scale_factor=2, scale_window=1000)
    net_with_grad = ParallelTrainOneStepWithLossScaleCell(net, optimizer=optimizer, scale_sense=update_cell,
                                                          parallel_config=config)
    model = Model(net_with_grad)

    model.train(1, dataset, dataset_sink_mode=False)


def test_transformer_model_head():
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)

    class Net(nn.Cell):
        def __init__(self, parallel_config):
            self.embedding = VocabEmbedding(vocab_size=200, embedding_size=20, parallel_config=config)
            self.net = Transformer(encoder_layers=1,
                                   decoder_layers=2,
                                   hidden_size=64,
                                   num_heads=8,
                                   ffn_hidden_size=64,
                                   src_seq_length=20,
                                   tgt_seq_length=20,
                                   parallel_config=parallel_config)
            self.head = Linear(in_channels=64, out_channels=200)
            self.loss = CrossEntropyLoss(classes=10, parallel_config=config)

        def construct(self, x1, x2, x3, x4, x5, y):
            predict, _, _ = self.network(x1, x2, x3, x4, x5)
            return self.loss(predict, y)

    encoder_input_value = Tensor(np.ones((2, 20, 64)), mstype.float32)
    encoder_input_mask = Tensor(np.ones((2, 1, 20, 20)), mstype.float16)
    decoder_input_value = Tensor(np.ones((2, 10, 64)), mstype.float32)
    decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), mstype.float16)
    memory_mask = Tensor(np.ones((2, 1, 10, 20)), mstype.float16)
    label = Tensor(np.ones((2, 10)), mstype.int32)
    net = NetWithLossFiveInputs(Net(config))
    net = _VirtualDatasetCell(net)
    params = net.trainable_params()
    optimizer = AdamWeightDecay(params)
    dataset = Dataset(encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask,
                      memory_mask, label)
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=1024, scale_factor=2, scale_window=1000)
    net_with_grad = ParallelTrainOneStepWithLossScaleCell(net, optimizer=optimizer, scale_sense=update_cell,
                                                          parallel_config=config)
    model = Model(net_with_grad)

    model.train(1, dataset, dataset_sink_mode=False)


def test_pipeline_single_transformer():
    set_auto_parallel_context(device_num=32, pipeline_stages=pipeline_config.pp, global_rank=0,
                              parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)

    net = Transformer(encoder_layers=1,
                      decoder_layers=2,
                      hidden_size=64,
                      num_heads=8,
                      ffn_hidden_size=64,
                      src_seq_length=20,
                      tgt_seq_length=20,
                      parallel_config=pipeline_config)

    encoder_input_value = Tensor(np.ones((2, 20, 64)), mstype.float32)
    encoder_input_mask = Tensor(np.ones((2, 1, 20, 20)), mstype.float16)
    decoder_input_value = Tensor(np.ones((2, 10, 64)), mstype.float32)
    decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), mstype.float16)
    memory_mask = Tensor(np.ones((2, 1, 10, 20)), mstype.float16)
    net = NetWithLossFiveInputs(net)
    net = PipelineCell(net, config.micro_size)
    net = _VirtualDatasetCell(net)
    params = net.infer_param_pipeline_stage()
    optimizer = AdamWeightDecay(params)
    dataset = Dataset(encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask,
                      memory_mask)
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=1024, scale_factor=2, scale_window=1000)
    net_with_grad = ParallelTrainPipelineOneStepWithLossScaleCell(net, optimizer=optimizer,
                                                                  scale_sense=update_cell,
                                                                  parallel_config=config)
    model = Model(net_with_grad)

    model.train(1, dataset, dataset_sink_mode=False)


def test_encoder():
    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = VirtualLoss()
            self.network = network

        def construct(self, x1, x2):
            predict, _ = self.network(x1, x2)
            return self.loss(predict)

    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    net = TransformerEncoder(num_layers=2,
                             hidden_size=8,
                             ffn_hidden_size=64,
                             seq_length=16,
                             num_heads=8,
                             parallel_config=config)

    encoder_input_value = Tensor(np.ones((2, 16, 8)), mstype.float32)
    encoder_input_mask = Tensor(np.ones((2, 1, 16, 16)), mstype.float16)

    net = NetWithLoss(net)

    dataset = Dataset(encoder_input_value, encoder_input_mask)

    model = Model(net)

    model.train(1, dataset, dataset_sink_mode=False)


def test_decoder():
    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = VirtualLoss()
            self.network = network

        def construct(self, x1, x2, x3, x4):
            predict, _, _ = self.network(x1, x2, x3, x4)
            return self.loss(predict)

    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    net = TransformerDecoder(num_layers=1,
                             hidden_size=16,
                             ffn_hidden_size=8,
                             num_heads=8,
                             seq_length=10,
                             parallel_config=config)

    encoder_input_value = Tensor(np.ones((2, 20, 16)), mstype.float32)
    decoder_input_value = Tensor(np.ones((2, 10, 16)), mstype.float32)
    decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), mstype.float16)
    memory_mask = Tensor(np.ones((2, 1, 10, 20)), mstype.float16)

    net = NetWithLoss(net)

    dataset = Dataset(decoder_input_value, decoder_input_mask, encoder_input_value, memory_mask)

    model = Model(net)
    model.train(1, dataset, dataset_sink_mode=False)


def test_vocabembedding_dp_true():
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)

    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = VirtualLoss()
            self.network = network

        def construct(self, x1):
            predict, _ = self.network(x1)
            return self.loss(predict)

    class GradWrap(nn.Cell):
        def __init__(self, network):
            super(GradWrap, self).__init__()
            self.network = network

        def construct(self, x1):
            return grad_all(self.network)(x1)

    net = VocabEmbedding(vocab_size=100, embedding_size=16, parallel_config=config)
    net = NetWithLoss(net)
    encoder_input_value = Tensor(np.ones((2, 64)), mstype.int32)
    dataset = Dataset(encoder_input_value)

    model = Model(net)
    model.train(1, dataset, dataset_sink_mode=False)


def test_vocabembedding_dp_false():
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)

    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = VirtualLoss()
            self.network = network

        def construct(self, x1):
            predict, _ = self.network(x1)
            return self.loss(predict)

    class GradWrap(nn.Cell):
        def __init__(self, network):
            super(GradWrap, self).__init__()
            self.network = network

        def construct(self, x1):
            return grad_all(self.network)(x1)

    net = VocabEmbedding(vocab_size=160, embedding_size=16, parallel_config=config)
    net = NetWithLoss(net)
    encoder_input_value = Tensor(np.ones((2, 64)), mstype.int32)
    dataset = Dataset(encoder_input_value)

    model = Model(net)
    model.train(1, dataset, dataset_sink_mode=False)


def test_parallel_cross_entroy_loss_semi_auto_parallel():
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)

    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = CrossEntropyLoss()
            self.network = network

        def construct(self, x1, x2, x3):
            predict, _ = self.network(x1)
            return self.loss(predict, x2, x3)

    class GradWrap(nn.Cell):
        def __init__(self, network):
            super(GradWrap, self).__init__()
            self.network = network

        def construct(self, x1):
            return grad_all(self.network)(x1)

    net = VocabEmbedding(vocab_size=160, embedding_size=16, parallel_config=config)
    net = NetWithLoss(net)
    embed_ids = Tensor(np.ones((2, 64)), mstype.int32)
    labels = Tensor(np.ones((2 * 64,)), mstype.int32)
    input_mask = Tensor(np.ones((2 * 64,)), mstype.int32)
    dataset = Dataset(embed_ids, labels, input_mask)

    model = Model(net)
    model.train(1, dataset, dataset_sink_mode=False)


def test_transformer_encoder_predict():
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)

    class Net(nn.Cell):
        def __init__(self, batch, seq_length, parallel_config):
            super(Net, self).__init__()
            self.no_equal = P.NotEqual()
            self.seq_length = seq_length
            self.batch = batch
            self.mask = AttentionMask(seq_length)
            self.embedding = VocabEmbedding(vocab_size=200, embedding_size=20, parallel_config=config)
            self.net = TransformerEncoder(num_layers=2,
                                          batch_size=batch,
                                          hidden_size=64,
                                          num_heads=8,
                                          ffn_hidden_size=64,
                                          seq_length=seq_length,
                                          parallel_config=parallel_config)
            self.head = Linear(in_channels=64, out_channels=200)

        def construct(self, input_ids, current_index, init_reset=True, batch_valid_length=None):
            attention_mask = self.mask(input_ids)
            embed, _ = self.embedding(input_ids)
            predict, _ = self.network(embed, attention_mask, current_index, init_reset, batch_valid_length)
            return predict

    backbone = Net(parallel_config=config)
    eval_net = EvalNet(backbone, generate=True, pad_token=6, seq_length=20)
    eval_net.set_train()

    encoder_input_id = Tensor(np.ones((2, 20,)), mstype.float32)
    net = NetWithLossFiveInputs(Net(config))
    net = _VirtualDatasetCell(net)
    model = Model(net)
    sample = Sampler(top_p=0.8, top_k_num=0.3, use_pynative=False)
    generator = Generator(model=model, end_token=6, frequency_penalty=0.6, presence_penalty=0.8,
                          max_generate_length=20, seq_length=20, vocab_size=20, sampler=sample)

    res = generator.predict(encoder_input_id)
