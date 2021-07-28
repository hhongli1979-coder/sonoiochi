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
from mindspore.ops import functional as F
import mindspore.ops as P
from mindspore.nn.parallel import TransformerEncoder, TransformerDecoder, Transformer, TransformerParallelConfig, \
    VocabEmbedding, ParallelTrainOneStepWithLossScaleCell, CrossEntropyLoss, ParallelConfig, EmbeddingParallelConfig
from mindspore.nn import Dense as Linear
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell
from mindspore.nn.optim import AdamWeightDecay
from mindspore.nn.wrap.cell_wrapper import PipelineCell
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


def run_total_transformer_model_head(e_layer,
                                     d_layer,
                                     arg_parallel_config):
    if arg_parallel_config.mp * arg_parallel_config.dp * arg_parallel_config.pp != 1:
        set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)

    class Net(nn.Cell):
        def __init__(self, en_layer, de_layer, parallel_config):
            super(Net, self).__init__()
            self.embedding = VocabEmbedding(vocab_size=240, embedding_size=20, parallel_config=config)
            self.network = Transformer(encoder_layers=en_layer,
                                       decoder_layers=de_layer,
                                       hidden_size=64,
                                       num_heads=8,
                                       ffn_hidden_size=64,
                                       parallel_config=parallel_config)
            self.head = Linear(in_channels=64, out_channels=200)
            self.loss = CrossEntropyLoss(parallel_config=config)

        def construct(self, x1, x2, x3, x4, x5, y, mask):
            predict, _, _ = self.network(x1, x2, x3, x4, x5)
            predict = P.Reshape()(predict, (-1, F.shape(predict)[-1]))
            return self.loss(predict, y, mask)

    encoder_input_value = Tensor(np.ones((2, 20, 64)), mstype.float32)
    encoder_input_mask = Tensor(np.ones((2, 1, 20, 20)), mstype.float16)
    decoder_input_value = Tensor(np.ones((2, 10, 64)), mstype.float32)
    decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), mstype.float16)
    memory_mask = Tensor(np.ones((2, 1, 10, 20)), mstype.float16)
    label = Tensor(np.ones((2 * 10,)), mstype.int32)
    input_mask = Tensor(np.ones((2 * 10,)), mstype.float32)
    net = Net(en_layer=e_layer, de_layer=d_layer, parallel_config=arg_parallel_config)
    params = net.trainable_params()
    optimizer = AdamWeightDecay(params)
    dataset = Dataset(encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask,
                      memory_mask, label, input_mask)
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=1024, scale_factor=2, scale_window=1000)
    net_with_grad = ParallelTrainOneStepWithLossScaleCell(net, optimizer=optimizer, scale_sense=update_cell,
                                                          parallel_config=arg_parallel_config)
    model = Model(net_with_grad)

    model.train(1, dataset, dataset_sink_mode=False)


def test_transformer_model():
    set_auto_parallel_context(device_num=8, global_rank=0, parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    net = Transformer(encoder_layers=1,
                      decoder_layers=2,
                      hidden_size=64,
                      num_heads=8,
                      ffn_hidden_size=64,
                      parallel_config=config)

    encoder_input_value = Tensor(np.ones((2, 20, 64)), mstype.float32)
    encoder_input_mask = Tensor(np.ones((2, 1, 20, 20)), mstype.float16)
    decoder_input_value = Tensor(np.ones((2, 10, 64)), mstype.float32)
    decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), mstype.float16)
    memory_mask = Tensor(np.ones((2, 1, 10, 20)), mstype.float16)
    net = NetWithLossFiveInputs(net)
    params = net.trainable_params()
    optimizer = AdamWeightDecay(params)
    dataset = Dataset(encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask,
                      memory_mask)
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=1024, scale_factor=2, scale_window=1000)
    net_with_grad = ParallelTrainOneStepWithLossScaleCell(net, optimizer=optimizer, scale_sense=update_cell,
                                                          parallel_config=config)
    model = Model(net_with_grad)

    model.train(1, dataset, dataset_sink_mode=False)


def test_transformer_model_head_parallel_only_encoder():
    local_config = TransformerParallelConfig(dp=1, mp=8)
    run_total_transformer_model_head(e_layer=2, d_layer=0, arg_parallel_config=local_config)


def test_transformer_model_head_parallel():
    local_config = TransformerParallelConfig(dp=1, mp=8)
    run_total_transformer_model_head(e_layer=1, d_layer=1, arg_parallel_config=local_config)


def test_transformer_model_head_parallel_decoder():
    local_config = TransformerParallelConfig(dp=1, mp=8)
    with pytest.raises(ValueError):
        run_total_transformer_model_head(e_layer=0, d_layer=1, arg_parallel_config=local_config)


def test_transformer_model_head_stand_alone():
    local_config = TransformerParallelConfig(dp=1, mp=1)
    run_total_transformer_model_head(e_layer=2, d_layer=2, arg_parallel_config=local_config)


def test_pipeline_single_transformer():
    set_auto_parallel_context(device_num=32, pipeline_stages=pipeline_config.pp, global_rank=0,
                              parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)

    net = Transformer(encoder_layers=2,
                      decoder_layers=2,
                      hidden_size=64,
                      num_heads=8,
                      ffn_hidden_size=64,
                      parallel_config=pipeline_config)

    encoder_input_value = Tensor(np.ones((2, 20, 64)), mstype.float32)
    encoder_input_mask = Tensor(np.ones((2, 1, 20, 20)), mstype.float16)
    decoder_input_value = Tensor(np.ones((2, 10, 64)), mstype.float32)
    decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), mstype.float16)
    memory_mask = Tensor(np.ones((2, 1, 10, 20)), mstype.float16)
    net = NetWithLossFiveInputs(net)
    net = PipelineCell(net, pipeline_config.micro_size)
    params = net.infer_param_pipeline_stage()
    optimizer = AdamWeightDecay(params)
    dataset = Dataset(encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask,
                      memory_mask)
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=1024, scale_factor=2, scale_window=1000)
    net_with_grad = ParallelTrainOneStepWithLossScaleCell(net, optimizer=optimizer,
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


def test_transformer_parallel_config():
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


def test_parallel_config():
    parallel_test_config = ParallelConfig(dp=1, mp=3)

    with pytest.raises(ValueError):
        parallel_test_config.dp = 0

    with pytest.raises(TypeError):
        parallel_test_config.mp = False

    with pytest.raises(ValueError):
        parallel_test_config.mp = 0

    assert parallel_test_config.mp == 3


def test_embedding_parallel_config():
    parallel_test_config = EmbeddingParallelConfig(dp=1, mp=3, vocab_emb_dp=False)

    with pytest.raises(ValueError):
        parallel_test_config.dp = 0

    with pytest.raises(TypeError):
        parallel_test_config.mp = False

    with pytest.raises(ValueError):
        parallel_test_config.mp = 0

    with pytest.raises(TypeError):
        parallel_test_config.vocab_emb_dp = 0

    assert parallel_test_config.vocab_emb_dp == True
