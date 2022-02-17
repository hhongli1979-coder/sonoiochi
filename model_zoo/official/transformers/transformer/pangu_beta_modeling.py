import math
from mindspore.common.tensor import Tensor
import mindspore.nn as nn
from mindspore.nn import Cell
from mindspore.ops import composite as C
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.nn.wrap.loss_scale import TrainOneStepWithLossScaleCell
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell

from .transformer import EmbeddingLookup, Transformer
from .loss import CrossEntropyLoss
from .utils import ClipByGlobalNorm, grad_scale

# TODO elimitate this
GRADIENT_CLIP_TYPE = 1
GRADIENT_CLIP_VALUE = 1.0
clip_grad = C.MultitypeFuncGraph("clip_grad")


class PanGUBetaConfig:
    """
    PanGUConfig config class which defines the model size
    """

    def __init__(self,
                 batch_size=32,
                 src_seq_length=1024,
                 tgt_seq_length=1024,
                 vocab_size=50304,
                 hidden_size=768,
                 ffn_hidden_size=768,
                 encoder_num_layers=12,
                 decoder_num_layers=12,
                 num_heads=12,
                 post_layernorm_residual=False,
                 dropout_rate=0.1,
                 eos_token=6,
                 parallel_config=None):
        self.batch_size = batch_size
        self.src_seq_length = src_seq_length
        self.tgt_seq_length = tgt_seq_length
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.encoder_num_layers = encoder_num_layers
        self.decoder_num_layers = decoder_num_layers
        self.num_heads = num_heads
        self.eos_token = eos_token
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
        self.position_embedding = EmbeddingLookup(vocab_size=config.src_seq_length,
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


class PanGUEncoderDecoder(Cell):
    def __init__(self, config):
        super(PanGUEncoderDecoder, self).__init__()
        self.embedding = EmbeddingLayer(config)

        # Configure the shard configure of the Embedding layer
        # TODO: hide these settings
        self.embedding.set_comm_fusion(0)
        self.embedding.stage = 0

        # The shard setting of Transformer is set within the class StackedTransformer
        self.transformer = Transformer(encoder_layers=config.encoder_num_layers,
                                       decoder_layers=config.decoder_num_layers,
                                       hidden_size=config.hidden_size,
                                       ffn_hidden_size=config.ffn_hidden_size,
                                       num_heads=config.num_heads,
                                       src_seq_length=config.src_seq_length,
                                       tgt_seq_length=config.tgt_seq_length,
                                       attention_dropout_rate=config.dropout_rate,
                                       hidden_dropout_rate=config.dropout_rate,
                                       parallel_config=config.parallel_config)

        self.head = PanGuHead(weight=self.embedding.get_word_embedding_weight(),
                              hidden_size=config.hidden_size,
                              parallel_config=config.parallel_config)

        # TODO hidde this
        self.head.pipeline_stage = config.parallel_config.pipeline_stage - 1

    def construct(self, encoder_input_ids,
                  encoder_position,
                  encoder_masks=None,
                  decoder_inputs=None,
                  decoder_position=None,
                  decoder_masks=None,
                  memory_mask=None):
        encoder_embed = self.embedding(encoder_input_ids, encoder_position)

        decoder_embed = self.embedding(decoder_inputs, decoder_position)

        decoder_output = self.transformer(encoder_embed,
                                          encoder_masks,
                                          decoder_embed,
                                          decoder_masks,
                                          memory_mask)

        output = self.head(decoder_output)
        return output


class PanGUBetaForGeneration(Cell):
    """
    PanguAlpha training loss for generation.
    Args:
        config(PanGUConfig)
    Inputs:
        input_ids: the tokenized inputs
        past: the previous feature map
    Returns:
        output: Tensor, the loss of the network
    """

    def __init__(self, config):
        super(PanGUBetaForGeneration, self).__init__(auto_prefix=False)
        self.batch_size = config.batch_size
        self.network = PanGUEncoderDecoder(config=config)
        self.eos_token = config.eos_token
        self.loss = CrossEntropyLoss(classes=config.vocab_size,
                                     parallel_config=config.parallel_config)

        self.slice = P.StridedSlice().shard(((config.parallel_config.dp, 1),))
        self.not_equal = P.NotEqual().shard(((config.parallel_config.dp, 1), ()))
        self.batch_size = config.batch_size
        self.src_len = config.src_seq_length
        self.tgt_len = config.tgt_seq_length
        self.expand = P.ExpandDims().shard(((config.parallel_config.dp, 1, 1),))

    def construct(self, encoder_input_ids,
                  encoder_position,
                  encoder_mask,
                  decoder_inputs,
                  decoder_position,
                  decoder_mask,
                  memory_mask):
        # encoder_input_ids: batch x src_seq_length
        # encoder_position: batch x src_seq_length
        # encoder_mask: batch x src_seq_length x src_seq_length
        # decoder_inputs: batch x tgt_seq_length x (tgt_seq_length+1)
        # decoder_position: batch x tgt_seq_length
        # decoder_mask: batch x tgt_seq_length x tgt_seq_length
        # memory_mask: batch x tgt_seq_length x src_seq_length

        encoder_input_position = self.slice(encoder_position, (0, 0), (self.batch_size, self.src_len), (1, 1))
        encoder_attention_masks = encoder_mask
        encoder_attention_masks = self.expand(encoder_attention_masks, 1)

        decoder_token = self.slice(decoder_inputs, (0, 0), (self.batch_size, -1), (1, 1))
        label_mask = F.cast(self.not_equal(decoder_token, self.eos_token),
                            mstype.float32)
        decoder_mask = self.expand(decoder_mask, 1)
        memory_mask = self.expand(memory_mask, 1)
        logits = self.network(encoder_input_ids,
                              encoder_input_position,
                              encoder_attention_masks,
                              decoder_token,
                              decoder_position,
                              decoder_mask,
                              memory_mask)
        # Get label corresponding to input tokens
        labels = self.slice(decoder_inputs, (0, 1), (self.batch_size, self.tgt_len + 1),
                            (1, 1))
        output = self.loss(logits, labels, label_mask)
        return output


class PanguBetaTrainOneStepWithLossScaleCell(TrainOneStepWithLossScaleCell):
    """
    Encapsulation class of PanguBeta network training.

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
                 enable_global_norm=True,
                 config=None):
        if scale_update_cell is None:
            scale_update_cell = DynamicLossScaleUpdateCell(loss_scale_value=math.pow(2, 32),
                                                           scale_factor=2,
                                                           scale_window=1000)
        super(PanguBetaTrainOneStepWithLossScaleCell,
              self).__init__(network, optimizer, scale_update_cell)
        self.network = network
        self.config = config
        self.weights = optimizer.parameters
        self.optimizer = optimizer
        self.enable_global_norm = enable_global_norm
        self.clip = ClipByGlobalNorm(self.weights, config)
        self.cast = P.Cast()

    def construct(self, encoder_input_ids,
                  encoder_input_position,
                  encoder_attention_masks,
                  decoder_inputs,
                  decoder_position,
                  decoder_mask,
                  memory_mask):
        """Defines the computation performed."""
        weights = self.weights
        # Forward process
        loss = self.network(encoder_input_ids,
                            encoder_input_position,
                            encoder_attention_masks,
                            decoder_inputs,
                            decoder_position,
                            decoder_mask,
                            memory_mask)
        scaling_sens = self.scale_sense

        # alloc status and clear should be right before gradoperation
        status, scaling_sens = self.start_overflow_check(loss, scaling_sens)
        scaling_sens_filled = C.ones_like(loss) * F.cast(scaling_sens, F.dtype(loss))
        # Backward process using loss scale
        grads = self.grad(self.network,
                          weights)(encoder_input_ids,
                                   encoder_input_position,
                                   encoder_attention_masks,
                                   decoder_inputs,
                                   decoder_position,
                                   decoder_mask,
                                   memory_mask,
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
