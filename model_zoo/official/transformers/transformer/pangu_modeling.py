import math
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
import logging
from mindspore.ops import composite as C
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from .transformer import EmbeddingLookup, Transformer
from .loss import CrossEntropyLoss
from .utils import ClipByGlobalNorm, grad_scale
from mindspore.nn.wrap.loss_scale import TrainOneStepWithLossScaleCell
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell

# TODO elimitate this
GRADIENT_CLIP_TYPE = 1
GRADIENT_CLIP_VALUE = 1.0
clip_grad = C.MultitypeFuncGraph("clip_grad")


class PanGUConfig:
    """
    PanGUConfig config class which defines the model size
    """

    def __init__(self,
                 batch_size=32,
                 seq_length=1024,
                 vocab_size=50257,
                 hidden_size=768,
                 ffn_hidden_size=768,
                 num_layers=12,
                 num_heads=12,
                 expand_ratio=4,
                 post_layernorm_residual=False,
                 dropout_rate=0.1,
                 parallel_config=None):
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        # The expand ratio of feature size in FFN
        self.expand_ratio = expand_ratio
        # Use post-layernorm or pre-layernrom, default:pre-layernorm
        self.post_layernorm_residual = post_layernorm_residual
        self.dropout_rate = dropout_rate
        self.compute_dtype = mstype.float16
        self.parallel_config = parallel_config
        self.ffn_hidden_size = ffn_hidden_size

    def __str__(self):
        info = "[PANGUALPHAConfig]" + '===' * 10 + '\n'
        for k, v in self.__dict__.items():
            var_info = "{}:{}\n".format(k, v)
            info += var_info
        info += '=' * 10
        return info


class EmbeddingLayer(nn.Cell):
    def __init__(self, config):
        super(EmbeddingLayer, self).__init__()
        self.word_embedding = EmbeddingLookup(vocab_size=config.vocab_size,
                                              embedding_size=config.hidden_size,
                                              parallel_config=config.parallel_config)
        self.position_embedding = EmbeddingLookup(vocab_size=config.seq_length,
                                                  embedding_size=config.hidden_size,
                                                  parallel_config=config.parallel_config)

    def construct(self, input_ids, input_position):
        word_embedding, _ = self.word_embedding(input_ids)
        position_embedding, _ = self.position_embedding(input_position)

        return word_embedding + position_embedding

    def get_word_embedding_weight(self):
        return self.word_embedding.weight


class PanGuHead(Cell):
    """
    Head to get the logits of each token in the vocab
    Args:
        config(): the config of network
    Inputs:
        state: the output of the backbone
        embedding_table: the embedding table of the vocabulary
    Returns:
        logits: Tensor, the logits of the corresponding inputs
    """

    def __init__(self,
                 hidden_size,
                 weight,
                 compute_type=mstype.float16,
                 parallel_config=None):
        super(PanGuHead, self).__init__()
        if parallel_config.word_emb_dp:
            self.matmul = P.MatMul(transpose_b=True).shard(((parallel_config.dp, 1), (1, 1)))
        else:
            self.matmul = P.MatMul(transpose_b=True).shard(((parallel_config.dp, 1), (parallel_config.mp, 1)))
        self.hidden_size = hidden_size
        self.log_softmax = P.LogSoftmax(axis=-1)
        self.dtype = compute_type
        self.cast = P.Cast()
        self.weight = weight

    def construct(self, state):
        state = P.Reshape()(state, (-1, self.hidden_size))
        # output logits over vocabulary [bs*seq_length, vocab_size]
        logits = self.matmul(self.cast(state, self.dtype), self.cast(self.weight, self.dtype))
        return logits


class PanGUEncoder(Cell):
    def __init__(self, config):
        super(PanGUEncoder, self).__init__()
        self.embedding = EmbeddingLayer(config)

        # Configure the shard configure of the Embedding layer
        # TODO: hide these settings
        self.embedding.set_comm_fusion(0)
        self.embedding.stage = 0

        # The shard setting of Transformer is set within the class StackedTransformer
        self.encoder = Transformer(encoder_layers=config.encoder_layers,
                                   decoder_layers=0,
                                   hidden_size=config.hidden_size,
                                   ffn_hidden_size=config.ffn_hidden_size,
                                   num_heads=config.num_heads,
                                   src_seq_length=config.seq_length,
                                   tgt_seq_length=0,
                                   attention_dropout_rate=config.dropout_rate,
                                   hidden_dropout_rate=config.dropout_rate,
                                   parallel_config=config.parallel_config)

        self.head = PanGuHead(weight=self.embedding.get_word_embedding_weight(),
                              hidden_size=config.hidden_size,
                              parallel_config=config.parallel_config)

        # TODO hidde this
        self.head.pipeline_stage = config.parallel_config.pipeline_stage - 1

    def construct(self, encoder_inputs,
                  input_position,
                  encoder_masks):
        embed = self.embedding(encoder_inputs, input_position)
        # encoder_mask = self.create_encoder_mask(encoder_masks)
        encoder_output, encoder_layer_present = self.encoder(embed, encoder_masks)
        output = encoder_output

        output = self.head(output)
        return output


class PanGUForGeneration(Cell):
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

    def __init__(self, config):
        super(PanGUForGeneration, self).__init__(auto_prefix=False)
        self.batch_size = config.batch_size
        self.seq_length = config.seq_length
        self.eos_token = config.eos_token
        self.network = PanGUEncoder(config=config)
        self.loss = CrossEntropyLoss()
        # id for end_of_sentence, 6 in the vocabulary
        self.slice = P.StridedSlice().shard(((config.parallel_config.dp, 1),))
        self.not_equal = P.NotEqual().shard(((config.parallel_config.dp, 1), ()))
        self.batch_size = config.batch_size
        self.len = config.seq_length
        self.expand = P.ExpandDims().shard(((config.parallel_config.dp, 1, 1),))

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
                              encoder_attention_masks)
        # Get label corresponding to input tokens
        labels = self.slice(input_ids, (0, 1), (self.batch_size, self.len + 1),
                            (1, 1))
        # Loss
        output = self.loss(logits, labels, input_mask)
        return output


class PanguAlphaTrainOneStepWithLossScaleCell(TrainOneStepWithLossScaleCell):
    """
    Encapsulation class of PanguAlpha network training.

    Append an optimizer to the training network after that the construct
    function can be called to create the backward graph.

    Args:
        network (Cell): The training network. Note that loss function should have been added.
        optimizer (Optimizer): Optimizer for updating the weights.
        scale_update_cell (Cell): Cell to do the loss scale. Default: None.
    """

    def __init__(self,
                 network,
                 optimizer,
                 scale_update_cell=None,
                 enable_global_norm=False,
                 config=None):
        if scale_update_cell is None:
            scale_update_cell = DynamicLossScaleUpdateCell(loss_scale_value=math.pow(2, 32),
                                                           scale_factor=2,
                                                           scale_window=1000)
        super(PanguAlphaTrainOneStepWithLossScaleCell,
              self).__init__(network, optimizer, scale_update_cell)
        self.network = network
        self.config = config
        self.weights = optimizer.parameters
        self.optimizer = optimizer
        self.default_lr = Tensor([0.0], dtype=mstype.float32)
        self.enable_global_norm = enable_global_norm
        self.clip = ClipByGlobalNorm(self.weights, config)
        self.cast = P.Cast()

    def construct(self, input_ids, input_position=None, attention_mask=None, layer_past=None, sens=None):
        """Defines the computation performed."""
        weights = self.weights
        # Forward process
        loss = self.network(input_ids, input_position, attention_mask)
        scaling_sens = self.scale_sense

        # alloc status and clear should be right before gradoperation
        status, scaling_sens = self.start_overflow_check(loss, scaling_sens)
        scaling_sens_filled = C.ones_like(loss) * F.cast(scaling_sens, F.dtype(loss))
        # Backward process using loss scale
        grads = self.grad(self.network,
                          weights)(input_ids,
                                   input_position, attention_mask,
                                   scaling_sens_filled)

        # apply grad reducer on grads
        grads = self.grad_reducer(grads)
        grads = self.hyper_map(
            F.partial(grad_scale, scaling_sens), grads)

        if self.enable_global_norm:
            grads, _ = self.clip(grads)
        else:
            grads = self.hyper_map(
                F.partial(clip_grad, GRADIENT_CLIP_TYPE, GRADIENT_CLIP_VALUE),
                grads)
        # Check whether overflow
        cond = self.get_overflow_status(status, grads)
        overflow = self.process_loss_scale(cond)
        # If overflow, surpass weights update
        # if not, update weights
        if overflow:
            succ = False
        else:
            succ = self.optimizer(grads)
        return F.depend(loss, succ), cond, scaling_sens
