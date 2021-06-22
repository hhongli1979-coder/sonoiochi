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
# ============================================================================
"""
PanguAlpha train script
"""

import os
import math
import time
from mindspore import context
from mindspore.train.model import Model
import mindspore.communication.management as D
from mindspore.context import ParallelMode
import mindspore.nn as nn
from mindspore.train.callback import TimeMonitor, Callback
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell
import mindspore.common.dtype as mstype
from mindspore.parallel import set_algo_parameters
from mindspore.parallel._cost_model_context import _set_multi_subgraphs
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.nn.layer.transformer import EmbeddingLookup, ParallelConfig, CrossEntropyLoss, AttentionMask, \
    TransformerDecoderCell, TransformerEncoderCell, Head
from mindspore.nn.wrap.cell_wrapper import PipelineCell
from src.dataset import create_dataset
from src.pangu_alpha_config import PANGUALPHAConfig, set_parse
from src.pangu_alpha_wrapcell import PanguAlphaTrainOneStepWithLossScaleCell, VirtualDatasetOneInputCell, \
    PanguAlphaTrainPipelineWithLossScaleCell
from src.utils import LearningRate, get_args, FP32StateAdamWeightDecay


class LossCallBack(Callback):
    """
    Monitor the loss in training.
    If the loss in NAN or INF terminating training.
    """

    def __init__(self, dataset_size=-1, local_rank=0, has_trained_epoch=0, has_trained_step=0):
        super(LossCallBack, self).__init__()
        self._dataset_size = dataset_size
        self.local_rank = local_rank
        self.has_trained_epoch = has_trained_epoch
        self.has_trained_step = has_trained_step
        print("load has trained epoch :{} and step: {}".format(has_trained_epoch, has_trained_step), flush=True)

    def step_end(self, run_context):
        """
        Print loss after each step
        """
        cb_params = run_context.original_args()
        if self._dataset_size > 0 and self.local_rank % 8 == 0:
            percent, epoch_num = math.modf(cb_params.cur_step_num /
                                           self._dataset_size)
            if percent == 0:
                epoch_num -= 1
            date = time.asctime(time.localtime(time.time()))
            print("time: {} local_rank: {}, epoch: {}, step: {}, output is {}, overflow is {}, scale is {}".
                  format(date, int(self.local_rank), int(epoch_num) + int(self.has_trained_epoch),
                         cb_params.cur_step_num + int(self.has_trained_step), cb_params.net_outputs[0].asnumpy(),
                         cb_params.net_outputs[1].asnumpy(), cb_params.net_outputs[2].asnumpy()))


project_root = os.path.abspath(
    os.path.dirname(os.path.realpath(__file__)) + os.path.sep + "..")
print('project_root:', project_root)


class EmbeddingCell(nn.Cell):
    def __init__(self, vocab_size, embedding_size, parallel_config,
                 seq_length):
        super(EmbeddingCell, self).__init__()
        self.word_embedding = EmbeddingLookup(vocab_size=vocab_size,
                                              embedding_size=embedding_size,
                                              parallel_config=parallel_config)
        self.word_embedding.gather.add_prim_attr("parameter_start", 0)
        self.position_embedding = EmbeddingLookup(vocab_size=seq_length,
                                                  embedding_size=embedding_size,
                                                  parallel_config=parallel_config)

    def construct(self, input_ids, input_position):
        word_embedding, _ = self.word_embedding(input_ids)
        position_embedding, _ = self.position_embedding(input_position)

        return word_embedding + position_embedding

    def get_word_embedding_weight(self):
        return self.word_embedding.weight


class LanguageModel(nn.Cell):
    def __init__(self,
                 vocab_size,
                 hidden_size,
                 seq_length,
                 custom_embedding=None,
                 encoder_layers=3,
                 decoder_layers=3,  # TODO: move these param configure to the model_config
                 num_heads=2,
                 dropout_rate=0.1,
                 parallel_config=None):
        super(LanguageModel, self).__init__()
        if custom_embedding:
            self.embedding = custom_embedding()
        else:
            self.embedding = EmbeddingCell(vocab_size=vocab_size,
                                           seq_length=seq_length,
                                           embedding_size=hidden_size,
                                           parallel_config=parallel_config)

        # Configure the shard configure of the Embedding layer
        # TODO: hide these settings
        self.embedding.set_comm_fusion(0)
        self.embedding.pipeline_stage = 0

        # Obtain the attention mask from the inputs
        self.get_attention_mask = AttentionMask(seq_length=seq_length,
                                                parallel_config=parallel_config)

        # The shard setting of Transformer is set within the class StackedTransformer
        if encoder_layers > 0:
            self.encoder = TransformerEncoderCell(num_layers=encoder_layers,
                                                  hidden_size=hidden_size,
                                                  num_heads=num_heads,
                                                  seq_length=seq_length,
                                                  dropout_rate=dropout_rate,
                                                  parallel_config=parallel_config)
        else:
            self.encoder = None

        # Offset is needed as the encoder has consumed some flags.
        # so the decoder need to increase the flags based on the encoder layer
        if decoder_layers > 0:
            self.decoder = TransformerDecoderCell(num_layers=decoder_layers,
                                                  hidden_size=hidden_size,
                                                  parallel_config=parallel_config,
                                                  num_heads=num_heads,
                                                  seq_length=seq_length,
                                                  dropout_rate=dropout_rate,
                                                  offset=encoder_layers)
        else:
            self.decoder = None
        # TODO: give head stage
        # The shard setting of the head layer.
        # head layer is used for pooling the output of the block
        # if self.head:
        #     self.head.stage = parallel_config.stage_num - 1
        self.head = Head(weight=self.embedding.get_word_embedding_weight(),
                         hidden_size=hidden_size,
                         parallel_config=parallel_config)

        self.head = parallel_config.pipeline_stage - 1

    def construct(self, encoder_inputs,
                  input_position,
                  encoder_masks,
                  decoder_inputs,
                  decoder_masks):

        encoder_output = None
        output = None
        if self.encoder is not None:
            embed = self.embedding(encoder_inputs, input_position)
            # encoder_mask = self.create_encoder_mask(encoder_masks)
            encoder_output, encoder_layer_present = self.encoder(embed, encoder_masks)
            output = encoder_output

        if self.decoder is not None:
            target_embed = self.embedding(decoder_inputs, input_position)
            # decoder mask can be created outside of the model
            # decoder_mask = self.create_decoder_mask(decoder_masks)
            # Cross attention requires the output of the encoder.
            decoder_output, decoder_layer_present = self.decoder(target_embed,
                                                                 encoder_masks,
                                                                 encoder_output,
                                                                 decoder_masks)
            output = decoder_output

        output = self.head(output)
        return output


class PanguAlphaWithLoss(nn.Cell):
    """
    PanguAlpha training loss
    Args:
        network: backbone network of PanguAlpha
        loss: loss function, e.g., crossentropy
        eos_token: the end_of_sentence token
    Inputs:
        input_ids: the tokenized inputs
        past: the previous feature map
    Returns:
        output: Tensor, the loss of the network
    """

    def __init__(self, batch_size, seq_length,
                 network, loss, eos_token=6, parallel_config=None):
        super(PanguAlphaWithLoss, self).__init__(auto_prefix=False)
        self.network = network
        self.loss = loss
        # id for end_of_sentence, 6 in the vocabulary
        self.eos_token = eos_token
        self.slice = P.StridedSlice().shard(((parallel_config.dp, 1),))
        self.not_equal = P.NotEqual().shard(((parallel_config.dp, 1), ()))
        self.batch_size = batch_size
        self.len = seq_length
        self.get_attention_mask = AttentionMask(seq_length=seq_length,
                                                parallel_config=parallel_config)
        self.expand = P.ExpandDims().shard(((parallel_config.dp, 1, 1),))

    def construct(self, input_ids, input_position=None, attention_mask=None):
        r"""
        PanguAlphaWithLoss
        what is input_mask and attention_mask
        """
        # input_ids [bs, seq_length+1]
        # input_position [bs, seq_length] only available when eod_reset enabled
        # attention_mask [bs, seq_length, seq_length] only available when eod-reset enabled
        # Get input tokens [bs, seq_length]
        tokens = self.slice(input_ids, (0, 0), (self.batch_size, -1), (1, 1))

        input_position = self.slice(input_position, (0, 0), (self.batch_size, self.len), (1, 1))
        # attention_mask = self.slice_mask(attention_mask, (0, 0, 0),
        #                                    (self.batch_size, self.len, self.len),
        #                                     (1, 1, 1))
        # Check whether there is padding in inputs
        encoder_attention_masks = attention_mask
        encoder_attention_masks = self.expand(encoder_attention_masks, 1)
        input_mask = F.cast(self.not_equal(tokens, self.eos_token),
                            mstype.float32)
        # TODO: the input of seq_length in encoder is not same with the decoder
        # encoder_inputs: bs x seq_length
        # encoder_mask: bs x seq_length x seq_length
        # decoder_inputs: bs x seq_length
        # decoder_masks: bs x seq_length x seq_length
        # TODO: create encoder mask and decoder mask
        # encoder_attention_masks = self.get_attention_mask(input_mask)
        # TODO: do we need attention mask or just left attention mask?
        logits = self.network(tokens,
                              input_position,
                              encoder_attention_masks,
                              tokens,
                              encoder_attention_masks)
        # Get label corresponding to input tokens
        labels = self.slice(input_ids, (0, 1), (self.batch_size, self.len + 1),
                            (1, 1))
        # Loss
        output = self.loss(logits, labels, input_mask)
        return output


def run_train(args_opt):
    r"""
    The main training process.
    """
    device_id = int(os.getenv('DEVICE_ID'))
    # Set execution mode
    context.set_context(mode=context.GRAPH_MODE,
                        device_target="Ascend",
                        device_id=device_id)
    context.set_context(variable_memory_max_size="30GB")
    # Set parallel context
    if args_opt.distribute == "true":
        D.init()
        device_num = D.get_group_size()
        rank = D.get_rank()
        print("device_id is {}, rank_id is {}, device_num is {}".format(
            device_id, rank, device_num))

        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(
            parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL,
            gradients_mean=False,
            device_num=device_num,
            full_batch=bool(args_opt.full_batch),
            enable_parallel_optimizer=False)#bool(args_opt.optimizer_shard))
        set_algo_parameters(elementwise_op_strategy_follow=True)
        _set_multi_subgraphs()

    else:
        rank = 0
        device_num = 1

    # Set model property
    stages = 2
    model_parallel_num = args_opt.tensor_model_parallel_num
    data_parallel_num = int(device_num / model_parallel_num//stages)
    batch_size = args_opt.per_batch_size * data_parallel_num
    config = PANGUALPHAConfig(
        data_parallel_num=data_parallel_num,
        model_parallel_num=model_parallel_num,
        batch_size=batch_size,
        seq_length=args_opt.seq_length,
        vocab_size=args_opt.vocab_size,
        embedding_size=args_opt.embedding_size,
        num_layers=args_opt.num_layers,
        num_heads=args_opt.num_heads,
        expand_ratio=4,
        dropout_rate=0.1,
        compute_dtype=mstype.float16,
        stage_num=stages,
        micro_size=args_opt.micro_size,
        eod_reset=bool(args_opt.eod_reset),
        param_init_type=mstype.float32 if args_opt.param_init_type == 'fp32' else mstype.float16,
        word_emb_dp=True)
    config.mp = model_parallel_num
    config.dp = data_parallel_num
    print("===config is: ", config, flush=True)

    # Define network
    parallel_config = ParallelConfig(dp=data_parallel_num, mp=model_parallel_num, stages=stages)
    parallel_config.word_emb_dp = True
    context.set_auto_parallel_context(pipeline_stages=parallel_config.pipeline_stage)
    pangu_alpha = LanguageModel(encoder_layers=config.num_layers, decoder_layers=0,
                                num_heads=config.num_heads,  # TODO add paramemter check
                                vocab_size=config.vocab_size, hidden_size=config.embedding_size,
                                seq_length=config.seq_length, parallel_config=parallel_config)
    loss = CrossEntropyLoss(classes=config.vocab_size, parallel_config=parallel_config)
    pangu_alpha_with_loss = PanguAlphaWithLoss(batch_size=config.batch_size,
                                               seq_length=config.seq_length,
                                               network=pangu_alpha,
                                               parallel_config=parallel_config,
                                               loss=loss)
    pangu_alpha_with_loss = PipelineCell(pangu_alpha_with_loss, micro_size=4)
    pangu_alpha_with_loss = VirtualDatasetOneInputCell(pangu_alpha_with_loss)
    print("=====args_opt is: ", args_opt, flush=True)

    # Warm-up and cosine decay learning rate
    lr = LearningRate(learning_rate=args_opt.start_lr,
                      end_learning_rate=args_opt.end_lr,
                      warmup_steps=args_opt.warmup_step,
                      decay_steps=200000)

    per_stage_layers = config.num_layers // config.stage_num
    per_stage_devices = device_num // config.stage_num
    self_stage = rank // per_stage_devices
    range_min = self_stage * per_stage_layers
    range_max = range_min + per_stage_layers
    if self_stage == 0:
        params = []
        params.extend(pangu_alpha.embedding.trainable_params())
    elif self_stage == config.stage_num - 1:
        params = [pangu_alpha.embedding.word_embedding.weight]
    else:
        params = []
    for i in range(range_min, range_max):
        params.extend(pangu_alpha.backbone.blocks[i].trainable_params())

    # Set weight decay coefficient, zero for bias and layernorm, 1e-1 for rest
    decay_filter = lambda x: 'layernorm' not in x.name.lower() and "bias" not in x.name.lower()
    decay_params = list(filter(decay_filter, params))
    other_params = list(filter(lambda x: not decay_filter(x), params))
    group_params = [{
        'params': decay_params,
        'weight_decay': 1e-1
    }, {
        'params': other_params,
        'weight_decay': 0.0
    }, {
        'order_params': params
    }]
    if args_opt.optimizer == "lamb":
        optimizer = nn.Lamb(group_params, learning_rate=lr)
    else:
        optimizer = FP32StateAdamWeightDecay(group_params, learning_rate=lr, eps=1e-8, beta1=0.9, beta2=0.95)
    # Initial scaling sens
    loss_scale_value = math.pow(2, 32)
    epoch_num = args_opt.epoch_size
    # Dataset loading mindrecord files
    ds = create_dataset(config.batch_size, data_path=args_opt.data_url,
                        data_start_index=0, eod_reset=config.eod_reset, full_batch=bool(args_opt.full_batch),
                        eod_id=args_opt.eod_id, device_num=device_num, rank=rank, epoch=epoch_num)
    step_per_epoch = ds.get_dataset_size()
    callback_size = args_opt.sink_size
    actual_epoch_num = int(epoch_num * step_per_epoch / callback_size)
    callback = [
        TimeMonitor(callback_size),
        LossCallBack(callback_size, rank, 0, 0)
    ]
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=loss_scale_value, scale_factor=2, scale_window=1000)
    pangu_alpha_with_grads = PanguAlphaTrainPipelineWithLossScaleCell(
        pangu_alpha_with_loss, optimizer=optimizer, scale_update_cell=update_cell, enable_global_norm=True,
        config=config)
    model = Model(pangu_alpha_with_grads)
    print("Dataset size: {}, actual_epoch_num: {}".format(ds.get_dataset_size(), actual_epoch_num), flush=True)
    model.train(actual_epoch_num, ds, callbacks=callback, sink_size=callback_size, dataset_sink_mode=True)


if __name__ == "__main__":
    opt = get_args()
    set_parse(opt)
    run_train(opt)
