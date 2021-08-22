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
import pytest
import mindspore.common.dtype as mstype
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.context import set_auto_parallel_context, ParallelMode
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.nn.parallel import TransformerEncoder, TransformerDecoder, Transformer, TransformerParallelConfig, \
    VocabEmbedding, ParallelTrainOneStepWithLossScaleCell, ParallelTrainPipelineOneStepWithLossScaleCell, \
    CrossEntropyLoss, Linear, AttentionMask, Sampler, Generator, GeneratorIncremental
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


def get_data_inputs(batch_size, src_seq_length, tgt_seq_length, hidden_size, input_type):
    if input_type == 'transformer':
        encoder_input_value = Tensor(np.ones((batch_size, src_seq_length, hidden_size)), mstype.float32)
        encoder_input_mask = Tensor(np.ones((batch_size, 1, src_seq_length, src_seq_length)), mstype.float16)
        decoder_input_value = Tensor(np.ones((batch_size, tgt_seq_length, hidden_size)), mstype.float32)
        decoder_input_mask = Tensor(np.ones((batch_size, 1, tgt_seq_length, tgt_seq_length)), mstype.float16)
        memory_mask = Tensor(np.ones((batch_size, 1, tgt_seq_length, src_seq_length)), mstype.float16)
        return encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask, memory_mask
    elif input_type == 'transformer_label':
        encoder_input_value = Tensor(np.ones((batch_size, src_seq_length, hidden_size)), mstype.float32)
        encoder_input_mask = Tensor(np.ones((batch_size, 1, src_seq_length, src_seq_length)), mstype.float16)
        decoder_input_value = Tensor(np.ones((batch_size, tgt_seq_length, hidden_size)), mstype.float32)
        decoder_input_mask = Tensor(np.ones((batch_size, 1, tgt_seq_length, tgt_seq_length)), mstype.float16)
        memory_mask = Tensor(np.ones((batch_size, 1, tgt_seq_length, src_seq_length)), mstype.float16)
        label = Tensor(np.ones((batch_size * tgt_seq_length,)), mstype.int32)
        input_mask = Tensor(np.ones((batch_size * tgt_seq_length,)), mstype.float32)
        return encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask, memory_mask, label, input_mask
    elif input_type == 'encoder':
        encoder_input_value = Tensor(np.ones((batch_size, src_seq_length, hidden_size)), mstype.float32)
        encoder_input_mask = Tensor(np.ones((batch_size, 1, src_seq_length, src_seq_length)), mstype.float16)
        return encoder_input_value, encoder_input_mask

    elif input_type == 'decoder':
        encoder_input_value = Tensor(np.ones((batch_size, src_seq_length, hidden_size)), mstype.float32)
        decoder_input_value = Tensor(np.ones((batch_size, tgt_seq_length, hidden_size)), mstype.float32)
        decoder_input_mask = Tensor(np.ones((batch_size, 1, tgt_seq_length, tgt_seq_length)), mstype.float16)
        memory_mask = Tensor(np.ones((batch_size, 1, tgt_seq_length, src_seq_length)), mstype.float16)
        return encoder_input_value, decoder_input_value, decoder_input_mask, memory_mask


class EvalNet(nn.Cell):
    def __init__(self, backbone, batch_size, generate=False, pad_token=6, seq_length=1024):
        super(EvalNet, self).__init__(auto_prefix=False)
        self.backbone = backbone
        self.pad_token = pad_token
        self.argmax = P.Argmax()
        self.generate = generate
        self.batch_size = batch_size
        self.topk = P.TopK(sorted=True).shard(((1, 1),))
        self.gather = P.GatherV2().shard(((1, 1), (1,)))
        self.log_softmax = P.LogSoftmax().shard(((1, 1, 1),))
        self.get_attention_mask = AttentionMask(seq_length)

    def construct(self, input_ids, current_index, init_reset=True, batch_valid_length=None):
        """evaluation net"""
        logits = self.backbone(input_ids, current_index, init_reset, batch_valid_length)
        index = current_index.view(1, )
        logits = P.Reshape()(logits, (-1, F.shape(logits)[-1]))
        logits = self.gather(logits, index, 0)
        logits = logits.view(self.batch_size, 1, -1)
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
    batch_size = 2
    src_seq_length = 20
    tgt_seq_length = 10
    hidden_size = 64
    net = Transformer(encoder_layers=1,
                      decoder_layers=2,
                      batch_size=batch_size,
                      hidden_size=hidden_size,
                      num_heads=8,
                      ffn_hidden_size=64,
                      src_seq_length=src_seq_length,
                      tgt_seq_length=tgt_seq_length,
                      parallel_config=config)

    encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask, memory_mask \
        = get_data_inputs(batch_size=batch_size, src_seq_length=src_seq_length, tgt_seq_length=tgt_seq_length,
                          hidden_size=64, input_type='transformer')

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
    batch_size = 2
    src_seq_length = 20
    tgt_seq_length = 10

    class Net(nn.Cell):
        def __init__(self, parallel_config):
            super(Net, self).__init__()
            self.embedding = VocabEmbedding(vocab_size=240, embedding_size=20, parallel_config=config)
            self.network = Transformer(encoder_layers=1, decoder_layers=2, batch_size=batch_size, hidden_size=64,
                                       num_heads=8, ffn_hidden_size=64, src_seq_length=src_seq_length,
                                       tgt_seq_length=tgt_seq_length,
                                       parallel_config=parallel_config)
            self.head = Linear(in_channels=64, out_channels=200)
            self.loss = CrossEntropyLoss(parallel_config=config)

        def construct(self, x1, x2, x3, x4, x5, y, mask):
            predict, _, _ = self.network(x1, x2, x3, x4, x5)
            predict = P.Reshape()(predict, (-1, F.shape(predict)[-1]))
            return self.loss(predict, y, mask)

    encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask, memory_mask, label, input_mask \
        = get_data_inputs(batch_size=batch_size, src_seq_length=src_seq_length, tgt_seq_length=tgt_seq_length,
                          hidden_size=64, input_type='transformer_label')
    net = Net(config)
    net = _VirtualDatasetCell(net)
    params = net.trainable_params()
    optimizer = AdamWeightDecay(params)
    dataset = Dataset(encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask,
                      memory_mask, label, input_mask)
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=1024, scale_factor=2, scale_window=1000)
    net_with_grad = ParallelTrainOneStepWithLossScaleCell(net, optimizer=optimizer, scale_sense=update_cell,
                                                          parallel_config=config)
    model = Model(net_with_grad)

    model.train(1, dataset, dataset_sink_mode=False)


def test_pipeline_single_transformer():
    set_auto_parallel_context(device_num=32, pipeline_stages=pipeline_config.pp, global_rank=0,
                              parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    batch_size = 2
    src_seq_length = 20
    tgt_seq_length = 10
    net = Transformer(encoder_layers=2,
                      decoder_layers=2,
                      batch_size=batch_size,
                      hidden_size=64,
                      num_heads=8,
                      ffn_hidden_size=64,
                      src_seq_length=src_seq_length,
                      tgt_seq_length=tgt_seq_length,
                      parallel_config=pipeline_config)

    encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask, memory_mask \
        = get_data_inputs(batch_size=batch_size, src_seq_length=src_seq_length, tgt_seq_length=tgt_seq_length,
                          hidden_size=64, input_type='transformer')

    net = NetWithLossFiveInputs(net)
    net = PipelineCell(net, pipeline_config.micro_size)
    net = _VirtualDatasetCell(net)
    params = net.infer_param_pipeline_stage()
    optimizer = AdamWeightDecay(params)
    dataset = Dataset(encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask,
                      memory_mask)
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=1024, scale_factor=2, scale_window=1000)
    net_with_grad = ParallelTrainPipelineOneStepWithLossScaleCell(net, optimizer=optimizer,
                                                                  scale_sense=update_cell,
                                                                  parallel_config=pipeline_config)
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

    batch_size = 2
    seq_length = 16
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    net = TransformerEncoder(num_layers=2,
                             batch_size=batch_size,
                             hidden_size=8,
                             ffn_hidden_size=64,
                             seq_length=seq_length,
                             num_heads=8,
                             parallel_config=config)

    encoder_input_value, encoder_input_mask = get_data_inputs(batch_size=batch_size, src_seq_length=seq_length,
                                                              tgt_seq_length=seq_length,
                                                              hidden_size=8, input_type='encoder')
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

    batch_size = 2
    src_seq_length = 20
    tgt_seq_length = 10
    hidden_size = 16
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    net = TransformerDecoder(num_layers=1,
                             hidden_size=hidden_size,
                             ffn_hidden_size=8,
                             batch_size=batch_size,
                             num_heads=8,
                             src_seq_length=src_seq_length,
                             tgt_seq_length=tgt_seq_length,
                             parallel_config=config)

    encoder_input_value, decoder_input_value, decoder_input_mask, memory_mask = \
        get_data_inputs(batch_size=batch_size, src_seq_length=src_seq_length,
                        tgt_seq_length=tgt_seq_length,
                        hidden_size=hidden_size, input_type='decoder')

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

    net = VocabEmbedding(vocab_size=160, embedding_size=16, parallel_config=config)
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

    net = VocabEmbedding(vocab_size=160, embedding_size=16, parallel_config=config)
    net = NetWithLoss(net)
    encoder_input_value = Tensor(np.ones((2, 64)), mstype.int32)
    dataset = Dataset(encoder_input_value)

    model = Model(net)
    model.train(1, dataset, dataset_sink_mode=False)


def test_parallel_cross_entroy_loss_semi_auto_parallel():
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)

    class NetWithLoss(nn.Cell):
        def __init__(self, network, config_setting):
            super(NetWithLoss, self).__init__()
            self.loss = CrossEntropyLoss(config_setting)
            self.network = network

        def construct(self, x1, x2, x3):
            predict, _ = self.network(x1)
            predict = P.Reshape()(predict, (-1, 16))
            return self.loss(predict, x2, x3)

    net = VocabEmbedding(vocab_size=160, embedding_size=16, parallel_config=config)
    net = NetWithLoss(net, config)
    embed_ids = Tensor(np.ones((2, 64)), mstype.int32)
    labels = Tensor(np.ones((2 * 64,)), mstype.int32)
    input_mask = Tensor(np.ones((2 * 64,)), mstype.int32)
    dataset = Dataset(embed_ids, labels, input_mask)

    model = Model(net)
    model.train(1, dataset, dataset_sink_mode=False)


def test_config():
    parallel_test_config = TransformerParallelConfig(dp=1, mp=3)

    with pytest.raises(TypeError):
        parallel_test_config.dp = False

    with pytest.raises(ValueError):
        parallel_test_config.dp = 0

    with pytest.raises(TypeError):
        parallel_test_config.mp = False

    with pytest.raises(ValueError):
        parallel_test_config.mp = 0

    with pytest.raises(TypeError):
        parallel_test_config.pp = False

    with pytest.raises(ValueError):
        parallel_test_config.pp = 0

    with pytest.raises(TypeError):
        parallel_test_config.micro_size = False

    with pytest.raises(ValueError):
        parallel_test_config.micro_size = 0

    with pytest.raises(TypeError):
        parallel_test_config.gradient_aggregation_group = False

    with pytest.raises(ValueError):
        parallel_test_config.gradient_aggregation_group = 0

    with pytest.raises(TypeError):
        parallel_test_config.recompute = 1

    parallel_test_config.recompute = False

    assert not parallel_test_config.recompute


def test_transformer_encoder_predict_no_incremental():
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL,
                              full_batch=True)

    class Net(nn.Cell):
        def __init__(self, batch, seq_length, vocab_size, parallel_config):
            super(Net, self).__init__()
            self.no_equal = P.NotEqual()
            self.seq_length = seq_length
            self.batch = batch
            self.mask = AttentionMask(seq_length)
            self.embedding = VocabEmbedding(vocab_size=vocab_size, embedding_size=64, parallel_config=config)
            self.net = TransformerEncoder(num_layers=2,
                                          batch_size=batch,
                                          hidden_size=64,
                                          num_heads=8,
                                          ffn_hidden_size=64,
                                          seq_length=seq_length,
                                          use_past=False,
                                          parallel_config=parallel_config)
            self.expand_dim = P.ExpandDims().shard(((1, 1, 1),))

        def construct(self, input_ids, current_index, init_reset=True, batch_valid_length=None):
            attention_mask = self.mask(input_ids)
            attention_mask = self.expand_dim(attention_mask, 1)
            embed, _ = self.embedding(input_ids)
            predict, _ = self.net(embed, attention_mask, init_reset, batch_valid_length)
            return predict

    batch_size = 1
    vocab_length = 200
    backbone = Net(batch=batch_size, seq_length=20, vocab_size=vocab_length, parallel_config=config)
    eval_net = EvalNet(backbone, batch_size=batch_size, generate=True, pad_token=6, seq_length=20)
    eval_net.set_train(False)

    encoder_input_id = np.ones((batch_size, 10,))
    model = Model(eval_net)
    sample = Sampler(top_p=0.8, top_k_num=0.3, use_pynative=False)
    generator = Generator(model=model, end_token=6, frequency_penalty=0.6, presence_penalty=0.8,
                          max_generate_length=20, seq_length=20, vocab_size=20, sampler=sample)

    res = generator.predict(encoder_input_id)


def test_transformer_encoder_predict_incremental():
    set_auto_parallel_context(device_num=16, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL,
                              full_batch=True)

    class Net(nn.Cell):
        def __init__(self, batch, seq_length, hidden_size, vocab_size, use_past, parallel_config):
            super(Net, self).__init__()
            self.no_equal = P.NotEqual()
            self.seq_length = seq_length
            self.batch = batch
            self.mask = AttentionMask(seq_length)
            self.embedding = VocabEmbedding(vocab_size=vocab_size, embedding_size=hidden_size, parallel_config=config)
            self.net = TransformerEncoder(num_layers=2,
                                          batch_size=batch,
                                          hidden_size=hidden_size,
                                          num_heads=8,
                                          ffn_hidden_size=64,
                                          seq_length=seq_length,
                                          use_past=use_past,
                                          parallel_config=parallel_config)
            self.expand_dim = P.ExpandDims().shard(((1, 1, 1),))

        def construct(self, input_ids, current_index, init_reset=True, batch_valid_length=None):
            attention_mask = self.mask(input_ids)
            attention_mask = self.expand_dim(attention_mask, 1)
            embed, _ = self.embedding(input_ids)
            predict, _ = self.net(embed, attention_mask, init_reset, batch_valid_length)
            return predict

    batch_size = 1
    vocab_length = 40
    backbone = Net(batch=batch_size, seq_length=vocab_length, use_past=True, hidden_size=vocab_length,
                   vocab_size=vocab_length, parallel_config=config)
    eval_net = EvalNet(backbone, batch_size=batch_size, generate=True, pad_token=6, seq_length=20)
    eval_net.set_train(False)

    encoder_input_id = np.ones((batch_size, 10,))
    model = Model(eval_net)
    sample = Sampler(top_p=0.8, top_k_num=0.3, use_pynative=False)
    generator = GeneratorIncremental(model=model, end_token=6, frequency_penalty=0.6, presence_penalty=0.8,
                                     max_generate_length=1, seq_length=vocab_length, vocab_size=vocab_length,
                                     sampler=sample)

    res = generator.predict(encoder_input_id)
