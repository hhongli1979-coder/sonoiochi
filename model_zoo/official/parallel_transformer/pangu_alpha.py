from mindspore.nn.layer.transformer import LanguageModel, Head, ParallelConfig, CrossEntropyLoss
from mindspore import nn, Tensor, context
from mindspore.ops import operations as P
from mindspore.ops import functional as F
import mindspore.common.dtype as mstype
import numpy as np
import math
from mindspore.nn.learning_rate_schedule import LearningRateSchedule, PolynomialDecayLR, WarmUpLR, CosineDecayLR


class LearningRate(LearningRateSchedule):
    """
    Warmup-decay learning rate for PanguAlpha network.
    """
    def __init__(self,
                 learning_rate,
                 end_learning_rate,
                 warmup_steps,
                 decay_steps,
                 power=1.0,
                 use_cosine=True):
        super(LearningRate, self).__init__()
        self.warmup_flag = False
        if warmup_steps > 0:
            self.warmup_flag = True
            self.warmup_lr = WarmUpLR(learning_rate, warmup_steps)
        self.decay_lr = PolynomialDecayLR(learning_rate, end_learning_rate,
                                          decay_steps, power)
        self.cosine_decay_lr = CosineDecayLR(end_learning_rate, learning_rate,
                                             decay_steps)
        self.warmup_steps = Tensor(np.array([warmup_steps]).astype(np.float32))

        self.greater = P.Greater()
        self.one = Tensor(np.array([1.0]).astype(np.float32))
        self.cast = P.Cast()
        self.use_cosine = use_cosine

    def construct(self, global_step):
        """dynamic learning rate"""
        if not self.use_cosine:
            decay_lr = self.decay_lr(global_step)
        else:
            decay_lr = self.cosine_decay_lr(global_step)
        if self.warmup_flag:
            is_warmup = self.cast(self.greater(self.warmup_steps, global_step),
                                  mstype.float32)
            warmup_lr = self.warmup_lr(global_step)
            lr = (self.one - is_warmup) * decay_lr + is_warmup * warmup_lr
        else:
            lr = decay_lr
        return lr

class PanGUModel(nn.Cell):
    def __init__(self, encoder_layer,
                 decoder_layer,
                 seq_length,
                 hidden_size,
                 vocab_size,
                 parallel_config):
        super(PanGUModel, self).__init__()
        self.language_model = LanguageModel(encoder_layers=encoder_layer,
                                            decoder_layers=decoder_layer,
                                            seq_length=seq_length,
                                            vocab_size=vocab_size,
                                            hidden_size=hidden_size,
                                            parallel_config=parallel_config)
        self.head = Head(weight=self.language_model.embedding.weight)

    def construct(self, encoder_inputs,
                  encoder_mask,
                  decoder_inputs,
                  decoder_mask):
        # TODO: the input of seq_length in encoder is not same with the decoder
        # encoder_inputs: bs x seq_length
        # encoder_mask: bs x seq_length x seq_length
        # decoder_inputs: bs x seq_length
        # decoder_masks: bs x seq_length x seq_length
        output = self.language_model(encoder_inputs,
                                     encoder_mask,
                                     decoder_inputs,
                                     decoder_mask)
        logits = self.head(output)

        return logits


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

    def construct(self, input_ids, input_position=None, attention_mask=None):
        r"""
        PanguAlphaWithLoss
        """
        # input_ids [bs, seq_length+1]
        # input_position [bs, seq_length] only available when eod_reset enabled
        # attention_mask [bs, seq_length, seq_length] only available when eod-reset enabled
        # Get input tokens [bs, seq_length]
        tokens = self.slice(input_ids, (0, 0), (self.batch_size, -1), (1, 1))

        if self.eod_reset:
            input_position = self.slice(input_position, (0, 0), (self.batch_size, self.len), (1, 1))
            attention_mask = self.slice_mask(attention_mask, (0, 0, 0),
                                             (self.batch_size, self.len, self.len),
                                             (1, 1, 1))
        # Check whether there is padding in inputs
        input_mask = F.cast(self.not_equal(tokens, self.eos_token),
                            mstype.float32)
        logits = self.network(tokens, input_mask, input_position, attention_mask)
        # Get label corresponding to input tokens
        labels = self.slice(input_ids, (0, 1), (self.batch_size, self.len + 1),
                            (1, 1))
        # Loss
        output = self.loss(logits, labels, input_mask)
        return output

def run_train():
    parallel_config = ParallelConfig()
    parallel_config.word_emb_dp = True

    seq_length = 128
    batch_size = 4
    vocab_size = 100
    hidden_size = 128

    language_model = PanGUModel(encoder_layer=1, decoder_layer=1,
                                vocab_size=vocab_size, hidden_size=hidden_size,
                                seq_length=seq_length, parallel_config=parallel_config)
    loss_net = PanguAlphaWithLoss(batch_size, seq_length, language_model, CrossEntropyLoss,
                                  parallel_config=parallel_config)

    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')

    encoder_inputs = Tensor(np.ones(batch_size, seq_length).astype(np.int32))
    encoder_mask = Tensor(np.ones(batch_size, 1, seq_length, seq_length).astype(np.float32))
    decoder_inputs = Tensor(np.ones(batch_size, seq_length).astype(np.int32))
    decoder_mask = Tensor(np.ones(batch_size, 1, seq_length, seq_length).astype(np.float32))

    res = language_model(encoder_inputs,
                         encoder_mask,
                         decoder_inputs,
                         decoder_mask)

    print('Res is:', res.asnumpy())

if __name__ == '__main__':
    run_train()