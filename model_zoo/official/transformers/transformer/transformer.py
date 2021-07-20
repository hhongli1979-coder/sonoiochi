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
"""PanguAlpha model"""

import numpy as np
from mindspore.common.tensor import Tensor
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer, Normal, TruncatedNormal
from mindspore.common.seed import _get_graph_seed
from mindspore._checkparam import Validator
from mindspore.nn import Cell
import logging
import os
import math
from mindspore import context
import mindspore.communication.management as D
from mindspore.context import ParallelMode
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore.parallel import set_algo_parameters
from mindspore.parallel._cost_model_context import _set_multi_subgraphs
from mindspore.ops import operations as P
from mindspore.ops import functional as F

__all__ = [
    "Dropout",
    "LayerNorm",
    "Linear",
    "EmbeddingLookup",
    "MultiHeadAttention",
    "FeedForwardLayer",
    "TransformerEncoder",
    "TransformerDecoder",
    "TransformerEncoderLayer",
    "TransformerDecoderLayer",
    "Transformer",
    "position_encoding",
    "ParallelConfig"]


def position_encoding(length,
                      depth,
                      min_timescale=1,
                      max_timescale=1e4):
    """
    Create Tensor of sinusoids of different frequencies.

    Args:
        length (int): Length of the Tensor to create, i.e. Number of steps.
        depth (int): Hidden size.
        min_timescale (float): Default: 1.
        max_timescale (float): Default: 10000.

    Returns:
        Tensor of shape (length, depth)
    """
    depth = depth // 2
    positions = np.arange(length, dtype=np.float32)
    log_timescale_increment = (np.log(max_timescale / min_timescale) / (depth - 1))
    inv_timescales = min_timescale * np.exp(np.arange(depth, dtype=np.float32) * -log_timescale_increment)
    scaled_time = np.expand_dims(positions, 1) * np.expand_dims(inv_timescales, 0)
    x = np.concatenate([np.sin(scaled_time), np.cos(scaled_time)], axis=1)
    return x


class ParallelConfig:
    dp = 1
    mp = 1
    pipeline_stage = 1
    recompute = False
    optimizer_shard = True
    fusion_group = 1
    parallel_mode = ParallelMode.SEMI_AUTO_PARALLEL
    word_emb_dp = True

    @staticmethod
    def set_global_parallel_config(dp=1,
                                   mp=1,
                                   recompute=True,
                                   stages=1,
                                   optimizer_shard=True,
                                   fusion_group=4,
                                   parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL,
                                   word_emb_dp=True):
        ParallelConfig.dp = dp
        ParallelConfig.mp = mp
        ParallelConfig.pipeline_stage = stages
        ParallelConfig.optimizer_shard = optimizer_shard
        ParallelConfig.fusion_group = fusion_group
        ParallelConfig.recompute = recompute
        ParallelMode.parallel_mode = parallel_mode
        ParallelConfig.word_emb_dp = word_emb_dp


# TODO: what if the user want to data parallel?
def set_parallel_env(config=None):
    """
        Set parallel mode according to the config file.
    """
    device_id = int(os.getenv('DEVICE_ID', '0'))
    context.set_context(mode=context.GRAPH_MODE,
                        device_id=device_id,
                        variable_memory_max_size="30GB")

    # Set parallel context
    if config.pipeline_stage != 1 or config.mp != 1 or config.dp != 1:
        logging.info("Enabling parallel running...")
        D.init()
        device_num = D.get_group_size()
        rank = D.get_rank()
        logging.info("device_id is {}, rank_id is {}, device_num is {}".format(
            device_id, rank, device_num))

        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(
            parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL,
            pipeline_stages=config.pipeline_stages,
            enable_parallel_optimizer=bool(config.optimizer_shard))
        set_algo_parameters(elementwise_op_strategy_follow=True)
        _set_multi_subgraphs()

    else:
        logging.info("Single machine mode running...")


class Dropout(nn.Cell):
    r"""
        A Dropout Implements with P.DropoutGenMask and  P.DropoutDoMask for parallel training.
    """

    def __init__(self, keep_prob=0.5, dtype=mstype.float32):
        super(Dropout, self).__init__()
        if keep_prob <= 0 or keep_prob > 1:
            raise ValueError(
                "dropout probability should be a number in range (0, 1], but got {}".format(
                    keep_prob))
        Validator.check_subclass("dtype", dtype, mstype.number_type, self.cls_name)
        Validator.check_value_type('keep_prob', keep_prob, [float], self.cls_name)
        self.keep_prob = keep_prob
        self.is_ascend = context.get_context('device_target') in ["Ascend"]
        if self.is_ascend:
            seed0, seed1 = _get_graph_seed(0, "dropout")
            self.seed0 = seed0
            self.seed1 = seed1
            self.dtype = dtype
            self.get_shape = P.Shape()
            self.dropout_gen_mask = P.DropoutGenMask(Seed0=self.seed0, Seed1=self.seed1)
            self.dropout_do_mask = P.DropoutDoMask()
            self.cast = P.Cast()
        else:
            self.dropout = P.Dropout(keep_prob)

    def construct(self, x):
        r"""
           Input: a tensor
           Returns: a tensor
        """
        if not self.training:
            return x

        if not self.is_ascend:
            out, _ = self.dropout(x)
            return out

        if self.keep_prob == 1:
            return x

        shape = self.get_shape(x)
        dtype = P.DType()(x)
        keep_prob = self.cast(self.keep_prob, dtype)
        output = self.dropout_gen_mask(shape, keep_prob)
        return self.dropout_do_mask(x, output, keep_prob)

    def extend_repr(self):
        return 'keep_prob={}, dtype={}'.format(self.keep_prob, self.dtype)

    def shard(self, strategy):
        if self.is_ascend:
            self.dropout_gen_mask.shard(strategy)
            self.dropout_do_mask.shard(strategy)
        else:
            self.dropout.shard(strategy)


class LayerNorm(Cell):
    r"""
        A self-defined layer norm operation using reduce sum and reduce mean
    """

    def __init__(self, normalized_shape, dp=4, eps=1e-5):
        super(LayerNorm, self).__init__()
        self.gamma = Parameter(initializer('ones', normalized_shape), name="gamma", parallel_optimizer=False)
        self.beta = Parameter(initializer('zeros', normalized_shape), name="beta", parallel_optimizer=False)
        self.mean = P.ReduceMean(keep_dims=True).shard(((dp, 1, 1),))
        self.square = P.Square().shard(((dp, 1, 1),))
        self.sqrt = P.Sqrt().shard(((dp, 1, 1),))
        self.sub1 = P.Sub().shard(((dp, 1, 1), (dp, 1, 1)))
        self.sub2 = P.Sub().shard(((dp, 1, 1), (dp, 1, 1)))
        self.add = P.TensorAdd().shard(((dp, 1, 1), ()))
        self.eps = eps
        self.mul = P.Mul().shard(((dp, 1, 1), (1,)))
        self.add2 = P.TensorAdd().shard(((dp, 1, 1), (1,)))
        self.real_div = P.RealDiv().shard(((dp, 1, 1), (dp, 1, 1)))

    def construct(self, x):
        r"""
          x : batch x seq_length x hidden_size
        """
        mean = self.mean(x, -1)
        diff = self.sub1(x, mean)
        variance = self.mean(self.square(diff), -1)
        variance_eps = self.sqrt(self.add(variance, self.eps))
        output = self.real_div(diff, variance_eps)
        output = self.add2(self.mul(output, self.gamma), self.beta)
        return output


class Linear(nn.Dense):
    def __init__(self,
                 in_channels,
                 out_channels,
                 weight_init='normal',
                 bias_init='zeros',
                 has_bias=True,
                 activation=None,
                 compute_dtype=mstype.float16,
                 shard_output=True,
                 parallel_config=None):
        super(Linear, self).__init__(in_channels=in_channels,
                                     out_channels=out_channels,
                                     weight_init=weight_init,
                                     bias_init=bias_init,
                                     has_bias=has_bias,
                                     activation=activation)
        if activation and not isinstance(activation, str):
            raise ValueError("Activation can only be str, but found type {}".format(activation))
        self.act_name = activation
        self.dtype = compute_dtype
        self.cast = P.Cast()
        if has_bias:
            self.bias.parallel_optimizer = not shard_output
        if shard_output:
            self.matmul = P.MatMul().shard(((parallel_config.dp, 1), (1, parallel_config.mp)))
            self.add = P.TensorAdd().shard(((parallel_config.dp, parallel_config.mp), (parallel_config.mp,)))
        else:
            self.matmul = P.MatMul().shard(((parallel_config.dp, parallel_config.mp), (parallel_config.mp, 1)))
            self.add = P.TensorAdd().shard(((parallel_config.dp, 1), (1,)))
        if self.activation_flag:
            getattr(self.activation, self.act_name).shard(((parallel_config.dp, 1, parallel_config.mp),))
    def construct(self, x):
        out_shape = P.Shape()(x)[:-1] + (self.out_channels,)
        x = P.Reshape()(x, (-1, self.in_channels))
        weight = self.cast(self.weight, self.dtype)
        x = self.matmul(x, weight)
        x = self.add(x, self.cast(self.bias, self.dtype))
        output = P.Reshape()(x, out_shape)
        if self.activation_flag:
            output = self.activation(output)
        return output

class FeedForwardLayer(Cell):
    """
    The feedforward layer for each layer with two linear layers.
    The first linear is shard
    Args:
        config(PanguAlphaConfig): the config of network
    Inputs:
        x: output of the self-attention module
    Returns:
        output: Tensor, the output of this layer after mapping
    """

    def __init__(self, hidden_size,
                 ffn_hidden_size,
                 dropout_rate,
                 hidden_act='gelu',
                 parallel_config=None):
        super(FeedForwardLayer, self).__init__()
        input_size = hidden_size
        output_size = ffn_hidden_size
        # Project to ffn_hidden_size
        self.mapping = Linear(in_channels=input_size,
                              out_channels=output_size,
                              parallel_config=parallel_config,
                              activation=hidden_act,
                              shard_output=True)
        # Project back to embedding_size
        self.projection = Linear(in_channels=output_size,
                                 out_channels=input_size,
                                 parallel_config=parallel_config,
                                 shard_output=False)
        # self.activation = nn.GELU()
        # self.activation.gelu.shard(((parallel_config.dp, 1, parallel_config.mp),))
        self.dropout = Dropout(1 - dropout_rate)
        self.dropout.shard(((parallel_config.dp, 1, 1),))

    def construct(self, x):
        # [bs, seq_length, expand_ratio*embedding_size]
        hidden = self.mapping(x)
        output = self.projection(hidden)
        # [bs, seq_length, expand_ratio]
        output = self.dropout(output)
        return output


# TODO Generate the full matrix or not
class AttentionMask(Cell):
    r"""
    Get the attention matrix for self-attention module
    Args:
        config(PanguAlphaConfig): the config of network
    Inputs:
        input_mask: the mask indicating whether each position is a valid input
    Returns:
        attention_mask: the attention mask matrix with shape (batch_size, 1, seq_length, seq_length)
    """

    def __init__(self, seq_length, parallel_config=None):
        super(AttentionMask, self).__init__()
        self.reshape = P.Reshape()
        self.mul = P.BatchMatMul().shard(
            ((parallel_config.dp, 1, 1), (parallel_config.dp, 1, 1)))
        self.expand_dim = P.ExpandDims().shard(((1, 1),))
        ones = np.ones(shape=(seq_length, seq_length))
        # Default lower triangle mask matrix
        self.lower_triangle_mask = Tensor(np.tril(ones), mstype.float32)
        self.multiply = P.Mul().shard(((parallel_config.dp, 1, 1), (1, 1, 1)))

    def construct(self, input_mask):
        r"""
        Generate the attention mask matrix.
        """
        input_shape = P.Shape()(input_mask)
        shape_right = (input_shape[0], 1, input_shape[1])
        shape_left = input_shape + (1,)
        # Mask the padded inputs
        mask_left = self.reshape(input_mask, shape_left)
        mask_right = self.reshape(input_mask, shape_right)
        attention_mask = self.mul(mask_left, mask_right)
        lower_traiangle = self.expand_dim(self.lower_triangle_mask, 0)
        # [bs, seq_length, seq_length]
        attention_mask = self.multiply(
            attention_mask, lower_traiangle)
        return attention_mask


class EmbeddingLookup(Cell):
    """
    The embedding lookup table for vocabulary
    Args:
        config(PanguAlphaConfig): the config of network
    Inputs:
        input_ids: the tokenized inputs with datatype int32
    Returns:
        output: Tensor, the embedding vector for the input with shape (batch_size,
        seq_length, embedding_size)
        self.embedding_table: Tensor, the embedding table for the vocabulary
    """

    def __init__(self, vocab_size, embedding_size, parallel_config, param_init='normal'):
        super(EmbeddingLookup, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.weight = Parameter(initializer(param_init, [self.vocab_size, self.embedding_size]),
                                name='embedding_table')
        if parallel_config.word_emb_dp:
            self.gather = P.GatherV2().shard(((1, 1), (parallel_config.dp, 1)))
        else:
            self.gather = P.GatherV2().shard(((parallel_config.mp, 1), (1, 1)))

    def construct(self, input_ids):
        output = self.gather(self.weight, input_ids, 0)
        return output, self.weight


class MultiHeadAttention(Cell):
    """
    MultiHeadAttention module for each layer

    Args:
        config(PanguAlphaConfig): the config of network
    """

    def __init__(self, hidden_size,
                 from_seq_length,
                 to_seq_length,
                 num_heads,
                 dropout_rate=0.1,
                 compute_dtype=mstype.float16,
                 use_past=False,
                 parallel_config=None):
        super(MultiHeadAttention, self).__init__()
        # Output layer
        self.projection = Linear(in_channels=hidden_size,
                                 out_channels=hidden_size,
                                 compute_dtype=compute_dtype,
                                 parallel_config=parallel_config,
                                 shard_output=False)
        self.transpose = P.Transpose().shard(((parallel_config.dp, 1, parallel_config.mp, 1),))
        self.merger_head_transpose = P.Transpose().shard(
            ((parallel_config.dp, parallel_config.mp, 1, 1),))
        self.reshape = P.Reshape()
        self.n_head = num_heads
        # embedding size per head
        self.size_per_head = hidden_size // self.n_head
        self.concat_k = P.Concat(axis=3)
        self.concat_v = P.Concat(axis=2)
        self.multiply_data = Tensor([
            -10000.0,
        ], dtype=mstype.float32)
        self.batch_matmul = P.BatchMatMul().shard(
            ((parallel_config.dp, parallel_config.mp, 1, 1), (parallel_config.dp, parallel_config.mp, 1, 1)))
        self.real_div = P.RealDiv().shard(((parallel_config.dp, parallel_config.mp, 1, 1), ()))
        self.sub = P.Sub().shard(
            ((1,), (parallel_config.dp, 1, 1, 1)))
        self.mul = P.Mul().shard(
            ((parallel_config.dp, 1, 1, 1), (1,)))
        self.add = P.TensorAdd().shard(
            ((parallel_config.dp, 1, 1, 1), (parallel_config.dp, parallel_config.mp, 1, 1)))
        # Normalize factor for attention, sqrt(dk) as widely used
        self.scale_factor = Tensor(math.sqrt(self.size_per_head))
        self.use_past = use_past
        self.dropout = Dropout(1 - dropout_rate)
        self.dropout.shard(((parallel_config.dp, 1, 1),))
        self.prob_dropout = Dropout(1 - dropout_rate)
        self.prob_dropout.shard(
            ((parallel_config.dp, parallel_config.mp, 1, 1),))
        self.softmax = nn.Softmax()
        self.softmax.softmax.shard(((parallel_config.dp, parallel_config.mp, 1),))
        self.expand_dims = P.ExpandDims().shard(((parallel_config.dp, 1, 1),))

        # Query
        self.dense1 = Linear(hidden_size,
                             hidden_size,
                             parallel_config=parallel_config,
                             shard_output=True).to_float(compute_dtype)
        # Key
        self.dense2 = Linear(hidden_size,
                             hidden_size,
                             parallel_config=parallel_config,
                             shard_output=True).to_float(compute_dtype)
        # Value
        self.dense3 = Linear(hidden_size,
                             hidden_size,
                             parallel_config=parallel_config,
                             shard_output=True).to_float(compute_dtype)

    def construct(self, from_tensor, to_tensor, attention_mask, layer_past=None):
        """
        self-attention

        Inputs:
            from_tensor: the query vector
            to_tensor: the key and value vector.
            attention_mask: the attention mask matrix with shape (batch_size, 1,
            seq_length, seq_length)
            layer_past: the previous feature map

        Returns:
            output: Tensor, the output logit of this layer
            layer_present: Tensor, the feature map of current layer
        """

        from_tensor_original_shape = F.shape(from_tensor)
        from_tensor = F.reshape(from_tensor, (-1, from_tensor_original_shape[-1]))

        to_tensor_original_shape = F.shape(to_tensor)
        to_tensor = F.reshape(to_tensor, (-1, to_tensor_original_shape[-1]))

        # Self attention: query, key, value are derived from the same inputs
        query = self.dense1(from_tensor)
        key = self.dense2(to_tensor)
        value = self.dense3(to_tensor)
        # [bs, num_heads, seq_length, size_per_head]
        query = self.transpose(
            F.reshape(
                query,
                (-1, from_tensor_original_shape[1], self.n_head, self.size_per_head)),
            (0, 2, 1, 3))
        # [bs, num_heads, size_per_head, seq_length]
        key = self.transpose(
            F.reshape(
                key, (-1, to_tensor_original_shape[1], self.n_head, self.size_per_head)),
            (0, 2, 3, 1))
        # [bs, num_heads, seq_length, size_per_head]
        value = self.transpose(
            F.reshape(
                value,
                (-1, to_tensor_original_shape[1], self.n_head, self.size_per_head)),
            (0, 2, 1, 3))
        if self.use_past:
            past_value = layer_past[1]
            past_key = self.transpose(layer_past[0], (0, 1, 3, 2))
            key = self.concat_k((past_key, key))
            value = self.concat_v(past_value, value)
        layer_present = P.Pack()([self.transpose(key, (0, 1, 3, 2)), value])
        # attention considering attention mask
        if attention_mask is None:
            print("asd")
        attention = self._attn(query, key, value, attention_mask)
        # [bs, seq_length, embedding_size]
        attention_merge = self.merge_heads(attention)
        # Output
        output = self.projection(attention_merge)
        output = self.dropout(output)
        return output, layer_present

    def split_heads(self, x, transpose):
        """
        split 3d tensor to 4d and switch certain axes
        Inputs:
            x: input tensor
            transpose: tuple, the transpose sequence
        Returns:
            x_transpose: the 4d output
        """
        x_size = P.Shape()(x)
        new_x_shape = x_size[:-1] + (self.n_head, self.size_per_head)
        x = self.reshape(x, new_x_shape)
        x_transpose = self.transpose(x, transpose)
        return x_transpose

    def merge_heads(self, x):
        """
        convert a 4d input to a 3d output

        Inputs:
            x: input tensor

        Returns:
            x_merge: the 3d output
        """
        x = self.merger_head_transpose(
            x, (0, 2, 1, 3))  # bs, seq_length, head, size_per_head
        x_shape = P.Shape()(x)
        new_shape = x_shape[:-2] + (x_shape[-2] * x_shape[-1],)
        x_merge = self.reshape(x, new_shape)
        return x_merge

    def _attn(self, query, key, value, attention_mask):
        """
        Get the weighted score along the seq_length

        Inputs:
            query: the query matrix
            key: the key matrix
            value: the value matrix
            attention_mask: the attention mask matrix with shape (batch_size,
            1, seq_length, seq_length)
        Returns:
            weighted_values: Tensor, the weighted sum scores
        """
        # Normalize query and key before MatMul, default off
        # Attention score [bs, num_heads, seq_length, seq_length]
        score = self.batch_matmul(query, key)
        # Normalize after query and key MatMul
        score = self.real_div(
            score,
            P.Cast()(self.scale_factor, P.DType()(score)))

        ori_dtype = P.DType()(score)
        score = P.Cast()(score, mstype.float32)
        # Minus 10000 for the position where masked to exclude them from softmax
        multiplu_out = self.sub(
            P.Cast()(F.tuple_to_array((1.0,)), P.DType()(score)),
            P.Cast()(attention_mask, P.DType()(score)))

        adder = self.mul(multiplu_out, self.multiply_data)
        attention_scores = self.add(adder, score)

        shape = F.shape(attention_scores)
        # attention probs
        attention_probs = self.softmax(
            F.reshape(attention_scores,
                      (shape[0], -1, shape[-1])))
        attention_probs = P.Cast()(attention_probs, ori_dtype)
        attention_probs = F.reshape(attention_probs, shape)

        attention_probs = self.prob_dropout(attention_probs)
        # Weighted sum output [bs, num_heads, seq_length, size_per_head]
        weighted_values = self.batch_matmul(attention_probs, value)
        return weighted_values


class TransformerEncoderLayer(Cell):
    """
    The Transformer Encoder Block
    Args:
        config(PanguAlphaConfig): the config of network
    Inputs:
        x: the output of previous layer(input_ids for the first layer)
        attention_mask: the attention mask matrix with shape (batch_size, 1, seq_length, seq_length)
        layer_past: the previous feature map
    Returns:
        output: Tensor, the output logit of this layer
        layer_present: Tensor, the feature map of current layer
    """

    def __init__(self,
                 hidden_size,
                 ffn_hidden_size,
                 num_heads,
                 seq_length,
                 attention_dropout_rate=0.1,
                 hidden_dropout_rate=0.1,
                 post_layernorm_residual=False,
                 hidden_act='gelu',
                 parallel_config=None):
        super(TransformerEncoderLayer, self).__init__()

        self.layernorm1 = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)
        self.layernorm2 = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)

        self.attention = MultiHeadAttention(hidden_size=hidden_size,
                                            from_seq_length=seq_length,
                                            to_seq_length=seq_length,
                                            num_heads=num_heads,
                                            dropout_rate=attention_dropout_rate,
                                            parallel_config=parallel_config)
        # Feed Forward Network, FFN
        self.output = FeedForwardLayer(hidden_size=hidden_size,
                                       dropout_rate=hidden_dropout_rate,
                                       ffn_hidden_size=ffn_hidden_size,
                                       hidden_act=hidden_act,
                                       parallel_config=parallel_config)
        self.post_layernorm_residual = post_layernorm_residual
        self.add = P.TensorAdd().shard(((parallel_config.dp, 1, 1), (parallel_config.dp, 1, 1)))
        # Last activation of this layer will be saved for recompute in backward process
        # TODO: to be configureable ? #config.compute_dtype
        self.dtype = mstype.float16

    # TODO: change the input name?
    def construct(self, x, input_mask, layer_past=None):
        r"""
        The forward process of the block.
        """
        # [bs, seq_length, embedding_size]
        input_x = self.layernorm1(x)
        input_x = F.cast(input_x, self.dtype)
        attention, layer_present = self.attention(input_x, input_x, input_mask,
                                                  layer_past)
        # For post-layernorm the inputs for residual path are output of self-attention and output of layernorm
        if self.post_layernorm_residual:
            x = self.add(input_x, attention)
        # For pre-layernorm the inputs for residual path are output of self-attention and input of this layer
        else:
            x = self.add(x, attention)

        output_x = self.layernorm2(x)
        output_x = F.cast(output_x, self.dtype)
        mlp_logit = self.output(output_x)
        if self.post_layernorm_residual:
            output = self.add(output_x, mlp_logit)
        else:
            output = self.add(x, mlp_logit)
        return output, layer_present


class TransformerDecoderLayer(Cell):
    """
    The Transformer Decoder Block
    Args:
        config(PanguAlphaConfig): the config of network
    Inputs:
        x: the output of previous layer(input_ids for the first layer)
        attention_mask: the attention mask matrix with shape (batch_size, 1, seq_length, seq_length)
        layer_past: the previous feature map
    Returns:
        output: Tensor, the output logit of this layer
        layer_present: Tensor, the feature map of current layer
    """

    def __init__(self, hidden_size,
                 ffn_hidden_size,
                 num_heads,
                 seq_length,
                 attention_dropout_rate=0.1,
                 hidden_dropout_rate=0.1,
                 post_layernorm_residual=False,
                 hidden_act='gelu',
                 parallel_config=None):
        super(TransformerDecoderLayer, self).__init__()

        self.layernorm1 = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)
        self.layernorm2 = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)

        self.attention = MultiHeadAttention(hidden_size=hidden_size,
                                            from_seq_length=seq_length,
                                            to_seq_length=seq_length,
                                            num_heads=num_heads,
                                            dropout_rate=attention_dropout_rate,
                                            parallel_config=parallel_config)
        # Cross attention with the output of encoder as memory tensor
        self.cross_attention = MultiHeadAttention(hidden_size=hidden_size,
                                                  from_seq_length=seq_length,
                                                  to_seq_length=seq_length,
                                                  num_heads=num_heads,
                                                  parallel_config=parallel_config)
        self.cross_attention_layernorm = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)

        # Feed Forward Network, FFN
        self.output = FeedForwardLayer(hidden_size=hidden_size,
                                       dropout_rate=hidden_dropout_rate,
                                       ffn_hidden_size=ffn_hidden_size,
                                       hidden_act=hidden_act,
                                       parallel_config=parallel_config)
        self.post_layernorm_residual = post_layernorm_residual
        self.add = P.TensorAdd().shard(((parallel_config.dp, 1, 1), (parallel_config.dp, 1, 1)))
        # Last activation of this layer will be saved for recompute in backward process
        # TODO: to be configureable ? #config.compute_dtype
        self.dtype = mstype.float16

    def construct(self, hidden_stats,
                  decoder_mask,
                  encoder_output,
                  memory_mask,
                  layer_past=None):
        r"""
        The forward process of the block.
        """
        # [bs, seq_length, embedding_size]
        input_x = self.layernorm1(hidden_stats)
        input_x = F.cast(input_x, self.dtype)
        attention, layer_present = self.attention(input_x, input_x, decoder_mask, layer_past)
        # For post-layernorm the inputs for residual path are output of self-attention and output of layernorm
        if self.post_layernorm_residual:
            x = self.add(input_x, attention)
        # For pre-layernorm the inputs for residual path are output of self-attention and input of this layer
        else:
            x = self.add(hidden_stats, attention)

        middle_output = self.cross_attention_layernorm(x)
        middle_output = F.cast(middle_output, self.dtype)
        cross_attn_output, layer_present = self.cross_attention(middle_output, encoder_output,
                                                                memory_mask, layer_past)
        if self.post_layernorm_residual:
            x = self.add(middle_output, cross_attn_output)
        else:
            x = self.add(x, cross_attn_output)

        output_x = self.layernorm2(x)
        output_x = F.cast(output_x, self.dtype)
        mlp_logit = self.output(output_x)
        if self.post_layernorm_residual:
            output = self.add(output_x, mlp_logit)
        else:
            output = self.add(x, mlp_logit)
        return output, layer_present


def set_parallel_configure_for_layer(network, layer_id, offset, layers, parallel_config):
    # Used for the pipeline's stages setting
    network.pipeline_stage = (layer_id + offset) * parallel_config.pipeline_stage // layers
    # Used for optimizer's fusion tag
    network.set_comm_fusion(int(layer_id / parallel_config.fusion_group))
    # Used for enabling recomputation of the block
    if parallel_config.recompute:
        network.recompute()


class TransformerEncoder(Cell):
    def __init__(self,
                 num_layers,
                 hidden_size,
                 ffn_hidden_size,
                 seq_length,
                 num_heads,
                 attention_dropout_rate,
                 hidden_dropout_rate,
                 parallel_config,
                 hidden_act='gelu',
                 offset=0):
        super(TransformerEncoder, self).__init__()
        self.num_layers = num_layers
        self.blocks = nn.CellList()
        for i in range(num_layers):
            block = TransformerEncoderLayer(hidden_size=hidden_size,
                                            ffn_hidden_size=ffn_hidden_size,
                                            seq_length=seq_length,
                                            attention_dropout_rate=attention_dropout_rate,
                                            hidden_dropout_rate=hidden_dropout_rate,
                                            num_heads=num_heads,
                                            hidden_act=hidden_act,
                                            parallel_config=parallel_config)
            # TODO: the user can define this
            set_parallel_configure_for_layer(block, layer_id=i, offset=offset,
                                             layers=num_layers, parallel_config=parallel_config)
            self.blocks.append(block)

    def construct(self, hidden_states, attention_mask, layer_past=None):
        r"""
        The forward process of the block.
        """
        present_layer = ()
        # Loop through each self-attention layer
        for i in range(self.num_layers):
            hidden_states, present = self.blocks[i](hidden_states,
                                                    attention_mask,
                                                    layer_past)
            present_layer = present_layer + (present,)

        return hidden_states, present_layer


class TransformerDecoder(Cell):
    def __init__(self,
                 num_layers,
                 hidden_size,
                 ffn_hidden_size,
                 seq_length,
                 num_heads,
                 attention_dropout_rate,
                 hidden_dropout_rate,
                 parallel_config,
                 hidden_act='gelu',
                 offset=0):
        super(TransformerDecoder, self).__init__()
        self.num_layers = num_layers
        self.blocks = nn.CellList()
        for i in range(num_layers):
            block = TransformerDecoderLayer(hidden_size=hidden_size,
                                            ffn_hidden_size=ffn_hidden_size,
                                            seq_length=seq_length,
                                            attention_dropout_rate=attention_dropout_rate,
                                            hidden_dropout_rate=hidden_dropout_rate,
                                            num_heads=num_heads,
                                            hidden_act=hidden_act,
                                            parallel_config=parallel_config)

            # Used for the pipeline's stages setting
            set_parallel_configure_for_layer(block, layer_id=i, offset=offset,
                                             layers=num_layers, parallel_config=parallel_config)
            self.blocks.append(block)

    def construct(self, hidden_states, attention_mask, encoder_output=None, memory_mask=None, layer_past=None):
        r"""
        The forward process of the block.
        """
        present_layer = ()
        # Loop through each self-attention layer
        for i in range(self.num_layers):
            hidden_states, present = self.blocks[i](hidden_states,
                                                    attention_mask,
                                                    encoder_output,
                                                    memory_mask,
                                                    layer_past)
            present_layer = present_layer + (present,)

        return hidden_states, present_layer


class Transformer(nn.Cell):
    def __init__(self,
                 hidden_size,
                 ffn_hidden_size,
                 src_seq_length,
                 tgt_seq_length,
                 encoder_layers=3,
                 decoder_layers=3,  # TODO: move these param configure to the model_config
                 num_heads=2,
                 custom_encoer=None,
                 custom_decoder=None,
                 attention_dropout_rate=0.1,
                 hidden_dropout_rate=0.1,
                 hidden_act='gelu',
                 parallel_config=ParallelConfig):
        super(Transformer, self).__init__()

        # The shard setting of Transformer is set within the class StackedTransformer
        if encoder_layers > 0:
            self.encoder = TransformerEncoder(num_layers=encoder_layers,
                                              hidden_size=hidden_size,
                                              ffn_hidden_size=ffn_hidden_size,
                                              num_heads=num_heads,
                                              seq_length=src_seq_length,
                                              attention_dropout_rate=attention_dropout_rate,
                                              hidden_dropout_rate=hidden_dropout_rate,
                                              hidden_act=hidden_act,
                                              parallel_config=parallel_config)
        else:
            self.encoder = None

        # Offset is needed as the encoder has consumed some flags.
        # so the decoder need to increase the flags based on the encoder layer
        if decoder_layers > 0:
            self.decoder = TransformerDecoder(num_layers=decoder_layers,
                                              hidden_size=hidden_size,
                                              ffn_hidden_size=ffn_hidden_size,
                                              parallel_config=parallel_config,
                                              num_heads=num_heads,
                                              seq_length=tgt_seq_length,
                                              attention_dropout_rate=attention_dropout_rate,
                                              hidden_dropout_rate=hidden_dropout_rate,
                                              hidden_act=hidden_act,
                                              offset=encoder_layers)
        else:
            self.decoder = None

    def construct(self, encoder_inputs=None,
                  encoder_masks=None,
                  decoder_inputs=None,
                  decoder_masks=None,
                  memory_mask=None):

        encoder_output = None
        output = None
        if self.encoder is not None:
            encoder_output, encoder_layer_present = self.encoder(encoder_inputs, encoder_masks)
            output = encoder_output

        if self.decoder is not None:
            # decoder mask can be created outside of the model
            decoder_output, decoder_layer_present = self.decoder(decoder_inputs,
                                                                 decoder_masks,
                                                                 encoder_output,
                                                                 memory_mask)
            output = decoder_output
        return output
