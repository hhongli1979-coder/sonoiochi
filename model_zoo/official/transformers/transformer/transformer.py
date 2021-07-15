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
import math
import numpy as np
import mindspore.nn as nn
from mindspore.common.tensor import Tensor
from mindspore.common.parameter import Parameter
import mindspore.common.dtype as mstype
from mindspore.common.initializer import initializer, Normal, TruncatedNormal
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore import context
from mindspore.common.seed import _get_graph_seed
from mindspore._checkparam import Validator
from mindspore.nn import Cell
import logging
from mindspore import context

import os
import math
from mindspore import context
from mindspore.train.model import Model
import mindspore.communication.management as D
from mindspore.context import ParallelMode
import mindspore.nn as nn
from mindspore.train.callback import TimeMonitor, Callback
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell
from mindspore.nn.wrap.cell_wrapper import _VirtualDatasetCell
import mindspore.common.dtype as mstype
from mindspore.parallel import set_algo_parameters
from mindspore.parallel._cost_model_context import _set_multi_subgraphs
from mindspore.ops import operations as P
from mindspore.ops import functional as F

__all__ = [
    "Dropout",
    "LayerNorm",
    "ParallelEmbeddingLookup",
    "MultiHeadAttention",
    "FeedForwardLayer",
    "TransformerEncoder",
    "TransformerDecoder",
    "TransformerEncoderCell",
    "TransformerDecoderCell",
    "ParallelConfig"]


class ParallelConfig:
    dp = 1
    mp = 1
    stages = 1
    recompute = True
    optimizer_shard = True
    fusion_group = 1

    @staticmethod
    def set_global_parallel_config(dp=1,
                                   mp=1,
                                   recompute=True,
                                   stages=1,
                                   optimizer_shard=True,
                                   fusion_group=4):
        ParallelConfig.dp = dp
        ParallelConfig.mp = mp
        ParallelConfig.pipeline_stages = stages
        ParallelConfig.optimizer_shard = optimizer_shard
        ParallelConfig.fusion_group = fusion_group
        ParallelConfig.recompute = recompute


# TODO: what if the user want to data parallel?
def set_parallel_env(config=None):
    device_id = int(os.getenv('DEVICE_ID', '0'))
    context.set_context(mode=context.GRAPH_MODE,
                        device_id=device_id,
                        variable_memory_max_size="30GB")

    # Set parallel context
    if config:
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

class Dropout(Cell):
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


class LayerNorm(Cell):
    r"""
        A self-defined layer norm operation using reduce sum and reduce mean
    """

    def __init__(self, normalized_shape, dp=4, eps=1e-5, scale=1e-3):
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
        self.scale_div = P.RealDiv().shard(((dp, 1, 1), ()))
        self.scale_mul = P.Mul().shard(((dp, 1, 1), ()))
        self.scale = scale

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


class LinearRowParallel(Cell):
    """
    A mapping function with a 3d input
    Args:
        input_size: the size of the last dimension of the input tensor
        output_size: the desired size of the last dimension of the output tensor
        dtype: the compute datatype
        scale: the scale factor for initialization
    Inputs:
        x: the 3d input
    Returns:
        output: Tensor, a 3d tensor after projection
    """

    # 优化：matmul，dtype, mapping_output
    def __init__(self, input_size, output_size,
                 param_init_type=mstype.float32,
                 compute_dtype=mstype.float16,
                 scale=1.0, parallel_config=None):
        super(LinearRowParallel, self).__init__()
        self.output_size = output_size
        self.input_size = input_size
        self.weight = Parameter(initializer(Normal(sigma=0.02 * scale),
                                            [input_size, output_size], param_init_type),
                                name="mapping_weight")
        self.bias = Parameter(initializer("zeros", [
            output_size,
        ], param_init_type),
                              name="mapping_bias",
                              parallel_optimizer=False)
        self.dtype = compute_dtype
        self.cast = P.Cast()
        self.add = P.TensorAdd().shard(((parallel_config.dp, 1), (1,)))
        self.matmul = P.MatMul().shard(
            ((parallel_config.dp, parallel_config.mp), (parallel_config.mp, 1)))

    def construct(self, x):
        out_shape = P.Shape()(x)[:-1] + (self.output_size,)
        x = P.Reshape()(x, (-1, self.input_size))
        weight = self.cast(self.weight, self.dtype)
        x = self.matmul(x, weight)
        x = self.add(x, self.cast(self.bias, self.dtype))
        output = P.Reshape()(x, out_shape)
        return output


class LinearColumnParallel(Cell):
    """
    A mapping function with a 3d input
    Args:
        input_size: the size of the last dimension of the input tensor
        output_size: the desired size of the last dimension of the output tensor
        dtype: the compute datatype
        scale: the scale factor for initialization
    Inputs:
        x: the 3d input
    Returns:
        output: Tensor, a 3d tensor after projection
    """

    def __init__(self, input_size, output_size,
                 param_init_type=mstype.float32,
                 compute_dtype=mstype.float16,
                 scale=1.0, parallel_config=None):
        super(LinearColumnParallel, self).__init__()
        self.output_size = output_size
        self.input_size = input_size
        self.weight = Parameter(initializer(Normal(sigma=0.02 * scale),
                                            [input_size, output_size],
                                            param_init_type),
                                name="mapping_weight")
        self.bias = Parameter(initializer("zeros", [
            output_size,
        ], param_init_type),
                              name="mapping_bias")
        self.dtype = compute_dtype
        self.cast = P.Cast()
        self.add = P.TensorAdd().shard(((parallel_config.dp, parallel_config.mp), (parallel_config.mp,)))
        self.matmul = P.MatMul().shard(((parallel_config.dp, 1), (1, parallel_config.mp)))

    def construct(self, x):
        out_shape = P.Shape()(x)[:-1] + (self.output_size,)
        x = P.Reshape()(x, (-1, self.input_size))
        weight = self.cast(self.weight, self.dtype)
        x = self.matmul(x, weight)
        x = self.add(x, self.cast(self.bias, self.dtype))
        output = P.Reshape()(x, out_shape)
        return output


class FeedForwardLayer(Cell):
    """
    The output mapping module for each layer
    Args:
        config(PanguAlphaConfig): the config of network
        scale: scale factor for initialization
    Inputs:
        x: output of the self-attention module
    Returns:
        output: Tensor, the output of this layer after mapping
    """

    def __init__(self, hidden_size,
                 expand_ratio,
                 dropout_rate,
                 scale=1.0,
                 parallel_config=None):
        super(FeedForwardLayer, self).__init__()
        input_size = hidden_size
        output_size = hidden_size * expand_ratio
        # Project to expand_ratio*embedding_size
        self.mapping = LinearColumnParallel(input_size=input_size,
                                      output_size=output_size,
                                      scale=scale,
                                      parallel_config=parallel_config)
        # Project back to embedding_size
        self.projection = LinearRowParallel(input_size=output_size,
                                  output_size=input_size,
                                  scale=scale,
                                  parallel_config=parallel_config)
        self.activation = nn.GELU()
        self.activation.gelu.shard(((parallel_config.dp, 1, parallel_config.mp),))
        self.dropout = Dropout(1 - dropout_rate)
        self.dropout.dropout_gen_mask.shard(((parallel_config.dp, 1, 1),))
        self.dropout.dropout_do_mask.shard(((parallel_config.dp, 1, 1),))

    def construct(self, x):
        # [bs, seq_length, expand_ratio*embedding_size]
        hidden = self.activation(self.mapping(x))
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


class ParallelEmbeddingLookup(Cell):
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

    def __init__(self, vocab_size, embedding_size, parallel_config):
        super(ParallelEmbeddingLookup, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.weight = Parameter(initializer(
            Normal(0.02), [vocab_size, embedding_size]),
            name="embedding_table")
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
        scale: scale factor for initialization
        layer_idx: current layer index
    """

    def __init__(self, hidden_size,
                 seq_length,
                 num_heads,
                 dropout_rate=0.1,
                 param_init_type=mstype.float32,
                 compute_dtype=mstype.float16,
                 use_past=False,
                 scale=1.0,
                 layer_idx=None,
                 parallel_config=None):
        super(MultiHeadAttention, self).__init__()
        # Output layer
        self.projection = LinearRowParallel(input_size=hidden_size,
                                  output_size=hidden_size,
                                  scale=scale,
                                  compute_dtype=compute_dtype,
                                  param_init_type=param_init_type,
                                  parallel_config=parallel_config)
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
        self.scale = scale
        self.real_div = P.RealDiv().shard(((parallel_config.dp, parallel_config.mp, 1, 1), ()))
        self.sub = P.Sub().shard(
            ((1,), (parallel_config.dp, 1, 1, 1)))
        self.mul = P.Mul().shard(
            ((parallel_config.dp, 1, 1, 1), (1,)))
        self.add = P.TensorAdd().shard(
            ((parallel_config.dp, 1, 1, 1), (parallel_config.dp, parallel_config.mp, 1, 1)))
        # Normalize factor for attention, sqrt(dk) as widely used
        if self.scale:
            self.scale_factor = Tensor(math.sqrt(self.size_per_head))
        if layer_idx is not None:
            self.coeff = math.sqrt(layer_idx * math.sqrt(self.size_per_head))
            self.coeff = Tensor(self.coeff)
        self.use_past = use_past
        self.dropout = Dropout(1 - dropout_rate)
        self.dropout.dropout_gen_mask.shard(((parallel_config.dp, 1, 1),))
        self.dropout.dropout_do_mask.shard(((parallel_config.dp, 1, 1),))
        self.prob_dropout = Dropout(1 - dropout_rate)
        self.prob_dropout.dropout_gen_mask.shard(
            ((parallel_config.dp, parallel_config.mp, 1, 1),))
        self.prob_dropout.dropout_do_mask.shard(
            ((parallel_config.dp, parallel_config.mp, 1, 1),))
        self.softmax = nn.Softmax()
        self.softmax.softmax.shard(((parallel_config.dp, parallel_config.mp, 1),))
        self.expand_dims = P.ExpandDims().shard(((parallel_config.dp, 1, 1),))

        dense_shape = [hidden_size, hidden_size]
        bias_shape = [hidden_size]
        # Query
        self.dense1 = nn.Dense(hidden_size,
                               hidden_size,
                               weight_init=initializer(init='normal', shape=dense_shape,
                                                       dtype=param_init_type),
                               bias_init=initializer(init='zeros', shape=bias_shape,
                                                     dtype=param_init_type)).to_float(compute_dtype)
        self.dense1.matmul.shard(((parallel_config.dp, 1), (parallel_config.mp, 1)))
        self.dense1.bias_add.shard(((parallel_config.dp, parallel_config.mp), (parallel_config.mp,)))
        # Key
        self.dense2 = nn.Dense(hidden_size,
                               hidden_size,
                               weight_init=initializer(init='normal',
                                                       shape=dense_shape,
                                                       dtype=param_init_type),
                               bias_init=initializer(init='zeros',
                                                     shape=bias_shape,
                                                     dtype=param_init_type)).to_float(compute_dtype)
        self.dense2.matmul.shard(((parallel_config.dp, 1), (parallel_config.mp, 1)))
        self.dense2.bias_add.shard(((parallel_config.dp, parallel_config.mp), (parallel_config.mp,)))
        # Value
        self.dense3 = nn.Dense(hidden_size,
                               hidden_size,
                               weight_init=initializer(init='normal',
                                                       shape=dense_shape,
                                                       dtype=param_init_type),
                               bias_init=initializer(init='zeros',
                                                     shape=bias_shape,
                                                     dtype=param_init_type)).to_float(compute_dtype)
        self.dense3.matmul.shard(((parallel_config.dp, 1), (parallel_config.mp, 1)))
        self.dense3.bias_add.shard(((parallel_config.dp, parallel_config.mp), (parallel_config.mp,)))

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
        if not self.scale:
            query = query / F.cast(self.coeff, F.dtype(query))
            key = key / F.cast(self.coeff, F.dtype(key))

        # Attention score [bs, num_heads, seq_length, seq_length]
        score = self.batch_matmul(query, key)
        # Normalize after query and key MatMul, default on
        if self.scale:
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


class TransformerEncoder(Cell):
    """
    The Transformer Encoder Block
    Args:
        config(PanguAlphaConfig): the config of network
        layer_idx: current layer index
    Inputs:
        x: the output of previous layer(input_ids for the first layer)
        attention_mask: the attention mask matrix with shape (batch_size, 1, seq_length, seq_length)
        layer_past: the previous feature map
    Returns:
        output: Tensor, the output logit of this layer
        layer_present: Tensor, the feature map of current layer
    """

    def __init__(self, hidden_size,
                 num_heads,
                 seq_length,
                 dropout_rate,
                 layer_idx,
                 scale=1,
                 post_layernorm_residual=False,
                 parallel_config=None):
        super(TransformerEncoder, self).__init__()

        self.layernorm1 = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)
        self.layernorm2 = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)

        self.attention = MultiHeadAttention(hidden_size=hidden_size,
                                            seq_length=seq_length,
                                            num_heads=num_heads,
                                            dropout_rate=dropout_rate,
                                            scale=scale,
                                            layer_idx=layer_idx,
                                            parallel_config=parallel_config)
        # Feed Forward Network, FFN
        self.output = FeedForwardLayer(hidden_size=hidden_size,
                                       dropout_rate=dropout_rate,
                                       expand_ratio=4,  # TODO: make expand ratio as the input args?
                                       scale=scale,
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
        attention, layer_present = self.attention(input_x, input_mask,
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


class TransformerDecoder(Cell):
    """
    The Transformer Decoder Block
    Args:
        config(PanguAlphaConfig): the config of network
        layer_idx: current layer index
    Inputs:
        x: the output of previous layer(input_ids for the first layer)
        attention_mask: the attention mask matrix with shape (batch_size, 1, seq_length, seq_length)
        layer_past: the previous feature map
    Returns:
        output: Tensor, the output logit of this layer
        layer_present: Tensor, the feature map of current layer
    """

    def __init__(self, hidden_size,
                 num_heads,
                 seq_length,
                 dropout_rate,
                 layer_idx,
                 scale=1,
                 post_layernorm_residual=False,
                 parallel_config=None):
        super(TransformerDecoder, self).__init__()

        self.layernorm1 = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)
        self.layernorm2 = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)

        self.attention = MultiHeadAttention(hidden_size=hidden_size,
                                            seq_length=seq_length,
                                            num_heads=num_heads,
                                            dropout_rate=dropout_rate,
                                            scale=scale,
                                            layer_idx=layer_idx,
                                            parallel_config=parallel_config)
        # Cross attention with the output of encoder as memory tensor
        self.cross_attention = MultiHeadAttention(hidden_size=hidden_size,
                                                  seq_length=seq_length,
                                                  num_heads=num_heads,
                                                  scale=scale,
                                                  layer_idx=layer_idx,
                                                  parallel_config=parallel_config)
        self.cross_attention_layernorm = LayerNorm((hidden_size,), parallel_config.dp).to_float(mstype.float32)

        # Feed Forward Network, FFN
        self.output = FeedForwardLayer(hidden_size=hidden_size,
                                       dropout_rate=dropout_rate,
                                       expand_ratio=4,  # TODO: make expand ratio as the input args?
                                       scale=scale,
                                       parallel_config=parallel_config)
        self.post_layernorm_residual = post_layernorm_residual
        self.add = P.TensorAdd().shard(((parallel_config.dp, 1, 1), (parallel_config.dp, 1, 1)))
        # Last activation of this layer will be saved for recompute in backward process
        # TODO: to be configureable ? #config.compute_dtype
        self.dtype = mstype.float16

    def construct(self, hidden_stats,
                  decoder_mask,
                  encoder_output,
                  encode_decode_mask,
                  layer_past=None):
        r"""
        The forward process of the block.
        """
        # [bs, seq_length, embedding_size]
        input_x = self.layernorm1(hidden_stats)
        input_x = F.cast(input_x, self.dtype)
        attention, layer_present = self.attention(input_x, decoder_mask, layer_past)
        # For post-layernorm the inputs for residual path are output of self-attention and output of layernorm
        if self.post_layernorm_residual:
            x = self.add(input_x, attention)
        # For pre-layernorm the inputs for residual path are output of self-attention and input of this layer
        else:
            x = self.add(hidden_stats, attention)

        middle_output = self.cross_attention_layernorm(x)
        middle_output = F.cast(middle_output, self.dtype)
        # TODO: decoder layer present should be returned for the incremental decoding
        cross_attn_output, layer_present = self.cross_attention(middle_output, encoder_output,
                                                                encode_decode_mask, layer_past)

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


class TransformerEncoderCell(Cell):
    def __init__(self,
                 num_layers,
                 hidden_size,
                 seq_length,
                 num_heads,
                 dropout_rate,
                 parallel_config,
                 offset=0):
        super(TransformerEncoderCell, self).__init__()
        self.num_layers = num_layers
        self.blocks = nn.CellList()
        for i in range(num_layers):
            block = TransformerEncoder(hidden_size=hidden_size,
                                       seq_length=seq_length,
                                       dropout_rate=dropout_rate,
                                       num_heads=num_heads,
                                       layer_idx=i,  # TODO do we need the layer index?
                                       parallel_config=parallel_config)
            # Used for the pipeline's stages setting
            block.pipeline_stage = (i + offset) * parallel_config.pipeline_stage // num_layers
            # Used for optimizer's fusion tag
            block.set_comm_fusion(int(i / parallel_config.fusion_group))
            # Used for enabling recomputation of the block
            if parallel_config.recompute:
                block.recompute()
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


# TODO : make a base class named Cell and let the DecoderCell inherit it.
class TransformerDecoderCell(Cell):
    def __init__(self,
                 num_layers,
                 hidden_size,
                 seq_length,
                 num_heads,
                 dropout_rate,
                 parallel_config,
                 offset=0):
        super(TransformerDecoderCell, self).__init__()
        self.num_layers = num_layers
        self.blocks = nn.CellList()
        for i in range(num_layers):
            block = TransformerDecoder(hidden_size=hidden_size,
                                       seq_length=seq_length,
                                       dropout_rate=dropout_rate,
                                       num_heads=num_heads,
                                       layer_idx=i,
                                       parallel_config=parallel_config)
            # Used for the pipeline's stages setting
            block.pipeline_stage = (i + offset) * parallel_config.pipeline_stage // num_layers
            # Used for optimizer's fusion tag
            block.set_comm_fusion(int(i / parallel_config.fusion_group))
            # Used for enabling recomputation of the block
            if parallel_config.recompute:
                block.recompute()
            self.blocks.append(block)

    def construct(self, hidden_states, attention_mask, encoder_output=None, encoder_masks=None, layer_past=None):
        r"""
        The forward process of the block.
        """
        present_layer = ()
        # Loop through each self-attention layer
        for i in range(self.num_layers):
            hidden_states, present = self.blocks[i](hidden_states,
                                                    attention_mask,
                                                    encoder_output,
                                                    encoder_masks,
                                                    layer_past)
            present_layer = present_layer + (present,)

        return hidden_states, present_layer
