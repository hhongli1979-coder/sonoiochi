from mindspore import nn
import math
import numpy as np
import mindspore.nn as nn
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
import logging
from mindspore.ops import composite as C
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from .transformer import ParallelEmbeddingLookup, TransformerEncoderCell, TransformerDecoderCell
from .utils import ClipByGlobalNorm, grad_scale
from mindspore.nn.wrap.loss_scale import TrainOneStepWithLossScaleCell
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell


class EmbeddingCell(nn.Cell):
    def __init__(self, config):
        super(EmbeddingCell, self).__init__()
        self.word_embedding = ParallelEmbeddingLookup(vocab_size=config.vocab_size,
                                                      embedding_size=config.embedding_size,
                                                      parallel_config=config.parallel_config)
        self.position_embedding = ParallelEmbeddingLookup(vocab_size=config.seq_length,
                                                          embedding_size=config.embedding_size,
                                                          parallel_config=config.parallel_config)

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
        self.embedding.stage = 0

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