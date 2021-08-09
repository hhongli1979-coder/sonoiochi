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
"""Transformer Networks. This is an experimental interface that is subject to change and/or deletion."""
import math
import numpy as np
from mindspore.common.tensor import Tensor
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore import nn
from mindspore import log as logger
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.nn.cell import Cell
from mindspore._checkparam import Validator
from .layers import _LayerNorm, _Dropout, _Linear

__all__ = [
    "AttentionMask",
    "VocabEmbedding",
    "MultiHeadAttention",
    "FeedForward",
    "TransformerEncoder",
    "TransformerDecoder",
    "TransformerEncoderLayer",
    "TransformerDecoderLayer",
    "Transformer",
    "ParallelConfig",
    "EmbeddingParallelConfig",
    "TransformerParallelConfig"]


class _Config:
    r""" A basic class of the configure"""

    def __str__(self):
        info = "[ParallelConfig]" + '\n'
        for k, v in self.__dict__.items():
            var_info = "{}:{}\n".format(k, v)
            info += var_info
        return info


class ParallelConfig(_Config):
    r"""
        ParallelConfig for the setting the data parallel, model parallel

        Args:
            dp (int): The data parallel way. Default: 1
            mp (int): The model parallel way. Default: 1
        Supported Platforms:
            ``Ascend`` ``GPU``

        Examples:
            >>> config=ParallelConfig(dp=1, mp=1)
    """

    def __init__(self, dp=1, mp=1):
        self._dp = dp
        self._mp = mp

    @property
    def dp(self):
        return self._dp

    @dp.setter
    def dp(self, value):
        Validator.check_positive_int(value, "dp")
        self._dp = value

    @property
    def mp(self):
        return self._mp

    @mp.setter
    def mp(self, value):
        Validator.check_positive_int(value, "mp")
        self._mp = value


class EmbeddingParallelConfig(ParallelConfig):
    r"""
        EmbeddingParallelConfig for the setting the data parallel, model parallel and embedding parallel.

        Args:
            dp (int): The data parallel way. Default: 1
            mp (int): The model parallel way. Default: 1
            vocab_emb_dp (bool): Shard embedding in model parallel or data parallel. Default: True

        Supported Platforms:
            ``Ascend`` ``GPU``

        Examples:
            >>> config=EmbeddingParallelConfig(dp=1, mp=1, vocab_emb_dp=True)
    """

    def __init__(self, dp=1, mp=1, vocab_emb_dp=True):
        super(EmbeddingParallelConfig, self).__init__(dp=dp, mp=mp)
        self._vocab_emb_dp = vocab_emb_dp

    @property
    def vocab_emb_dp(self):
        return self._vocab_emb_dp

    @vocab_emb_dp.setter
    def vocab_emb_dp(self, value):
        Validator.check_bool(value, "vocab_emb_dp")
        self._vocab_emb_dp = value

    def get_parallel_config(self):
        r"""
            To obtain the ParallelConfig for the setting the data parallel, model parallel

            Supported Platforms:
                ``Ascend`` ``GPU``

            Examples:
                >>> config=EmbeddingParallelConfig(dp=1, mp=1, vocab_emb_dp=True)
                >>> parallel_config = config.get_parallel_config()
        """
        return ParallelConfig(dp=self.dp, mp=self.dp)

    def get_embedding_parallel_config(self):
        r"""
            To obtain the EmbeddingParallelConfig for the setting the data parallel, model parallel amd embedding
            parallel.

            Supported Platforms:
                ``Ascend`` ``GPU``

            Examples:
                >>> config=EmbeddingParallelConfig(dp=1, mp=1, vocab_emb_dp=True)
                >>> parallel_config = config.get_parallel_config()
        """
        return EmbeddingParallelConfig(dp=self.dp, mp=self.dp, vocab_emb_dp=self.vocab_emb_dp)


class TransformerParallelConfig(EmbeddingParallelConfig):
    r"""
        TransformerParallelConfig for the setting the global data parallel, model parallel and fusion group.
        The parallel configure setting

        Args:
            dp (int): The data parallel way. Default: 1
            mp (int): The model parallel way. Default: 1
            pp (int): The number of the pipeline stage. Should be a positive value. Default: 1.
            micro_size (int): The micore size of the batches for the pipeline training. Default: 1.
            gradient_aggregation_group (int): The fusion group size of the optimizer state sharding. Default: 4.
            recompute (bool): Enable recomputation of the transformer block or not. Default: False.
            vocab_emb_dp (bool): Shard embedding in model parallel or data parallel. Default: True

        Supported Platforms:
            ``Ascend`` ``GPU``

        Examples:
            >>> config=TransformerParallelConfig(dp=1, mp=1)
    """

    def __init__(self, dp=1, mp=1, pp=1, micro_size=1, recompute=False,
                 gradient_aggregation_group=4, vocab_emb_dp=True):
        super(TransformerParallelConfig, self).__init__(dp=dp, mp=mp, vocab_emb_dp=vocab_emb_dp)
        self._pp = pp
        self._micro_size = micro_size
        self._recompute = recompute
        self._gradient_aggregation_group = gradient_aggregation_group

    @property
    def recompute(self):
        return self._recompute

    @recompute.setter
    def recompute(self, value):
        Validator.check_bool(value, "recompute")
        self._recompute = value

    @property
    def gradient_aggregation_group(self):
        return self._gradient_aggregation_group

    @gradient_aggregation_group.setter
    def gradient_aggregation_group(self, value):
        Validator.check_positive_int(value, "gradient_aggregation_group")
        self._gradient_aggregation_group = value

    @property
    def micro_size(self):
        return self._micro_size

    @micro_size.setter
    def micro_size(self, value):
        Validator.check_positive_int(value, "micro_size")
        self._micro_size = value

    @property
    def pp(self):
        return self._pp

    @pp.setter
    def pp(self, value):
        Validator.check_positive_int(value, "pp")
        self._pp = value


# In case the user doesn't pass a config as args.
default_transformer_config = TransformerParallelConfig()
default_embedding_parallel_config = EmbeddingParallelConfig()
default_parallel_config = ParallelConfig()


class FeedForward(Cell):
    """
    The multilayer perceptron with two linear layers with dropout applied at final output. The first linear
    will project the input dimension from hidden_size to ffn_hidden_size, the second linear will project the
    dimension from ffn_hidden_size to hidden_size. The first linear is sharded on the relative dimension,
    the second linear is sharded on the output dimension.
    Args:
        hidden_size (int): The dimension of the inputs.
        ffn_hidden_size (int): The intermediate hidden size.
        dropout_rate (float): The dropout rate for the second linear's output.
        hidden_act (str): The activate type of the first linear, Default: gelu.
        parallel_config(ParallelConfig): the config of parallel setting, see `TransformerParallelConfig`
    Inputs:
        x: should be `[batch, seq_length, hidden_size]`.
    Returns:
        output: Tensor, the output of this layer after mapping. The shape is `[batch, seq_length, hidden_size]`.

    Supported Platforms:
        ``Ascend`` ``GPU``
    Examples:
        >>> model = FeedForward(hidden_size=15, ffn_hidden_size=30, dropout_rate=0.1)
        >>> tensor = Tensor(np.ones((2, 20, 15)), dtype.float32)
        >>> output = model(tensor)
    """

    def __init__(self, hidden_size,
                 ffn_hidden_size,
                 dropout_rate,
                 hidden_act='gelu',
                 param_init_type=mstype.float32,
                 parallel_config=default_parallel_config):
        super(FeedForward, self).__init__()
        if not isinstance(hidden_act, str):
            raise ValueError(f"The hidden_act should be a str type, but found {type(hidden_act)}")
        if not isinstance(parallel_config, ParallelConfig):
            raise ValueError(f"The parallel_config should be a ParallelConfig type, but found {type(parallel_config)}")
        dp = parallel_config.dp
        mp = parallel_config.mp
        input_size = hidden_size
        output_size = ffn_hidden_size
        # Project to ffn_hidden_size
        self.mapping = _Linear(in_channels=input_size,
                               out_channels=output_size,
                               activation=hidden_act,
                               transpose_b=False,
                               param_init_type=param_init_type)
        self.mapping.shard(strategy_bias=((dp, mp), (mp,)),
                           strategy_matmul=((dp, 1), (1, mp)),
                           strategy_activation=((dp, 1, mp),))
        # Project back to embedding_size
        self.projection = _Linear(in_channels=output_size,
                                  out_channels=input_size,
                                  transpose_b=False,
                                  param_init_type=param_init_type)
        self.projection.shard(strategy_bias=((dp, 1), (1,)),
                              strategy_matmul=((dp, mp), (mp, 1)))
        self.projection.bias.parallel_optimizer = False
        self.dropout = _Dropout(1 - dropout_rate)
        self.dropout.shard(((dp, 1, 1),))
        self.cast = P.Cast()

    def construct(self, x):
        x = self.cast(x, mstype.float16)
        # [bs, seq_length, ffn_hidden_size]
        hidden = self.mapping(x)
        output = self.projection(hidden)
        # [bs, seq_length, hidden_size]
        output = self.dropout(output)
        return output


class AttentionMask(Cell):
    r"""
    Get the Lower triangular matrix from the input mask. The input mask is a 2D tensor (N, seq_length) with 1s and 0s.
    1 indicates the current position is a valid token, otherwise not.
    Args:
        seq_length(int): the sequence length of the input tensor.
        parallel_config(ParallelConfig): the parallel configure
    Inputs:
        input_mask: the mask indicating whether each position is a valid input with (batch_size, seq_length)
    Outputs:
        attention_mask: the attention mask matrix with shape (batch_size, 1, seq_length, seq_length)

    Supported Platforms:
        ``Ascend`` ``GPU``

    Examples:
        >>> mask = nn.parallel.AttentionMask(seq_length=4)
        >>> mask_array = np.array([[1, 1, 1, 0]], np.int32)
        >>> inputs = Tensor(mask_array)
        >>> res = mask(inputs)
        [[[1, 0, 0, 0],
         [1, 1, 0, 0],
         [1, 1, 1, 0],
         [0, 0, 0, 0],]]
    """

    def __init__(self, seq_length, parallel_config=default_parallel_config):
        super(AttentionMask, self).__init__()
        Validator.check_positive_int(seq_length, "seq_length")
        if not isinstance(parallel_config, ParallelConfig):
            raise ValueError(f"The parallel_config should be a ParallelConfig type, but found {type(parallel_config)}")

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


class VocabEmbedding(Cell):
    """
    The embedding lookup table for vocabulary
    Args:
        vocab_size (int): Size of the dictionary of embeddings.
        embedding_size (int): The size of each embedding vector.
        param_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the embedding_table.
            Refer to class `initializer` for the values of string when a string
            is specified. Default: 'normal'.
        parallel_config(EmbeddingParallelConfig): the parallel config of network.
    Inputs:
        input_ids: the tokenized inputs with datatype int32 with shape (batch_size, seq_length)
    Outputs:
        output: Tensor, the embedding vector for the input with shape (batch_size,
        seq_length, embedding_size)
        self.weight: Tensor, the embedding table for the vocabulary

    Raises:
        ValueError: If the parallel_config.vocab_emb_dp is True, the vocab size is not a multiple of
            parallel_config.mp
    Supported Platforms:
        ``Ascend`` ``GPU``
    Examples:
        >>> model = VocabEmbedding(vocab_size=30, embedding_size=30)
        >>> tensor = Tensor(np.ones((20, 15)), dtype.int32)
        >>> output = model(tensor)
    """

    def __init__(self, vocab_size, embedding_size, parallel_config=default_transformer_config, param_init='normal'):
        super(VocabEmbedding, self).__init__()
        Validator.check_positive_int(vocab_size, "vocab_size")
        Validator.check_positive_int(embedding_size, "embedding_size")
        if not isinstance(parallel_config, EmbeddingParallelConfig):
            raise ValueError(f"The parallel_config should be a VocabEmbedding type, but found {type(parallel_config)}")

        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.embedding_table = Parameter(initializer(param_init, [self.vocab_size, self.embedding_size]),
                                         name='embedding_table', parallel_optimizer=False)
        if parallel_config.vocab_emb_dp:
            self.gather = P.GatherV2().shard(((1, 1), (parallel_config.dp, 1)))
        else:
            if self.vocab_size % parallel_config.mp != 0:
                raise ValueError(f"The vocab size of the embedding {self.vocab_size} must be a "
                                 f"multiple of parallel_config.mp {parallel_config.mp}.")
            self.gather = P.GatherV2().shard(((parallel_config.mp, 1), (1, 1)))

    def construct(self, input_ids):
        output = self.gather(self.embedding_table, input_ids, 0)
        return output, self.embedding_table


class MultiHeadAttention(Cell):
    """
    MultiHeadAttention module.

    Args:
        hidden_size(int): The hidden size of the input.
        num_heads(int): The number of the heads.
        hidden_dropout_rate(float): The dropout rate of the final output of the layer. Default:0.1
        attention_dropout_rate(float): The dropout rate of the attention scores. Default:0.1
        compute_dtype(mstype): The computation type. Default mstype.float16. The computation of the
            softmax will be converted to the float32.
        use_past(bool): Use the past state to compute. Default False.
        parallel_config(ParallelConfig): The parallel configure.
    Inputs:
        from_tensor: the query vector with shape (batch_size, src_seq_length, hidden_size).
        to_tensor: the key and value vector with shape (batch_size, tgt_seq_length, hidden_size).
        attention_mask: the attention mask matrix with shape (batch_size, 1, src_seq_length, tgt_seq_length)
        layer_past: the previous feature map

    Outputs:
        output: Tensor, the output logit of this layer
        layer_present: Tensor, the feature map of current layer

    Supported Platforms:
        ``Ascend`` ``GPU``
    Examples:
        >>> model = MultiHeadAttention(hidden_size=15, from_seq_length=20, to_seq_length=20,
        ...                            num_heads=3)
        >>> from_tensor = Tensor(np.ones((2, 20, 15)), dtype.float32)
        >>> to_tensor = Tensor(np.ones((2, 20, 15)), dtype.float16)
        >>> attention_mask = Tensor(np.ones((2, 1, 20, 20)), dtype.float16)
        >>> model(from_tensor, to_tensor, attention_mask)
    """

    def __init__(self, batch_size,
                 src_seq_length,
                 tgt_seq_length,
                 hidden_size,
                 num_heads,
                 hidden_dropout_rate=0.1,
                 attention_dropout_rate=0.1,
                 compute_dtype=mstype.float16,
                 softmax_comptue_type=mstype.float32,
                 param_init_type=mstype.float32,
                 use_past=False,
                 parallel_config=default_parallel_config):
        super(MultiHeadAttention, self).__init__()
        self.src_seq_length = src_seq_length
        self.tgt_seq_length = tgt_seq_length
        Validator.check_positive_int(num_heads, "num_heads")
        if num_heads % parallel_config.mp != 0:
            raise ValueError(f"The number of heads {num_heads} must be a "
                             f"multiple of parallel_config.mp {parallel_config.mp}.")
        # Output layer
        self.projection = _Linear(in_channels=hidden_size,
                                  out_channels=hidden_size,
                                  transpose_b=False,
                                  param_init_type=param_init_type).to_float(compute_dtype)
        self.projection.shard(strategy_bias=((parallel_config.dp, 1), (1,)),
                              strategy_matmul=((parallel_config.dp, parallel_config.mp), (parallel_config.mp, 1)))
        self.projection.bias.parallel_optimizer = False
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
        self.dropout = _Dropout(1 - hidden_dropout_rate)
        self.dropout.shard(((parallel_config.dp, 1, 1),))
        self.prob_dropout = _Dropout(1 - attention_dropout_rate)
        self.prob_dropout.shard(
            ((parallel_config.dp, parallel_config.mp, 1, 1),))
        self.softmax = nn.Softmax()
        self.softmax.softmax.shard(((parallel_config.dp, parallel_config.mp, 1),))
        self.expand_dims = P.ExpandDims().shard(((parallel_config.dp, 1, 1),))

        # Query
        self.dense1 = _Linear(hidden_size,
                              hidden_size,
                              param_init_type=param_init_type).to_float(compute_dtype)
        self.dense1.shard(strategy_matmul=((parallel_config.dp, 1), (parallel_config.mp, 1)),
                          strategy_bias=((parallel_config.dp, parallel_config.mp), (parallel_config.mp,)))
        # Key
        self.dense2 = _Linear(hidden_size,
                              hidden_size,
                              param_init_type=param_init_type).to_float(compute_dtype)
        self.dense2.shard(strategy_matmul=((parallel_config.dp, 1), (parallel_config.mp, 1)),
                          strategy_bias=((parallel_config.dp, parallel_config.mp), (parallel_config.mp,)))

        # Value
        self.dense3 = _Linear(hidden_size,
                              hidden_size,
                              param_init_type=param_init_type).to_float(compute_dtype)
        self.dense3.shard(strategy_matmul=((parallel_config.dp, 1), (parallel_config.mp, 1)),
                          strategy_bias=((parallel_config.dp, parallel_config.mp), (parallel_config.mp,)))
        self.dtype = compute_dtype
        self.softmax_dtype = softmax_comptue_type
        if self.use_past:
            # operators used for state reuse
            seq_range = np.arange(src_seq_length).reshape(1, 1, -1)
            self.range = Tensor(np.tile(seq_range, (batch_size, 1, 1)), mstype.int32)
            self.seq_length = src_seq_length
            self.attention_mask = Tensor(np.tril(np.ones(shape=(self.seq_length, self.seq_length))), mstype.int32)
            self.slice = P.StridedSlice().shard(((1, 1, 1, 1),))
            self.not_equal = P.NotEqual().shard(((1, 1, 1, 1), ()))
            self.reducesum = P.ReduceSum().shard(((1, 1, 1, 1),))
            self.expand_dims = P.ExpandDims().shard(((1, 1, 1),))
            self.tensor_le = P.LessEqual().shard(((1, 1, 1), (1, 1, 1)))
            self.add = P.TensorAdd().shard(((1, 1, 1, 1), (1, 1, 1, 1)))
            self.equal = P.Equal().shard(((1, 1, 1), (1, 1, 1)))
            self.sub1 = P.Sub().shard(((1,), ()))
            self.tile = P.Tile().shard(((1, 1, 1, 1),))
            self.less = P.Less().shard(((1, 1, 1), (1, 1, 1)))
            self.mul1 = P.Mul().shard(((1, 1, 1, 1), (1, 1, 1, 1)))

    def construct(self, from_tensor, to_tensor, attention_mask, key_past=None,
                  value_past=None, batch_valid_length=None):
        """
        multi head attention

        Inputs:
            from_tensor: output of previous layer
            attention_mask: the attention mask matrix with shape (batch_size, 1,
            seq_length, seq_length)
            key_past: previous saved key state
            value_past: previous saved value state
            batch_valid_length: the valid input seq_length without padding

        Returns:
            output: Tensor, the output logits of this layer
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
        # key and value for current token(s)
        key_present = key
        value_present = value
        if self.use_past:
            # The first graph with the input size of (bs, seq_length)
            if self.is_first_iteration:
                # Get the valid input length without padding
                valid_length_vector = F.cast(self.less(self.range, batch_valid_length.view(1, 1, -1)), self.dtype)
                # Cover the key and value numbers corresponding to the padding position
                key_present = self.mul1(key, self.expand_dims(valid_length_vector, 2))
                value_present = self.mul1(value, self.expand_dims(valid_length_vector, 3))
            # The second graph with the inpus size of (bs, 1)
            # the shape of query is (bs, num_heads, 1, size_per_head)
            # the shape of key is   (bs, num_heads, size_per_head, 1)
            # the shape of value is (bs, num_heads, 1, size_per_head)
            else:
                # Get the current token position index
                valid_length = self.reducesum(F.cast(self.not_equal(self.slice(key_past, (0, 0, 0, 0),
                                                                               (F.shape(to_tensor)[0], 1, 1, self.src_seq_length),
                                                                               (1, 1, 1, 1)),
                                                                    0), mstype.float32), (1, 2, 3))
                valid_length = F.reshape(valid_length, (-1, 1, 1))
                valid_length_vector = F.cast(self.equal(valid_length, self.range), self.dtype)
                # Pad the key and value to seq_length with only the position index not zero
                current_key = self.mul1(self.tile(key, (1, 1, 1, self.seq_length)),
                                        self.expand_dims(valid_length_vector, 2))
                current_value = self.mul1(self.tile(value, (1, 1, self.seq_length, 1)),
                                          self.expand_dims(valid_length_vector, 3))
                # Concat the previous saved state and current state
                key = self.add(key_past, current_key)
                value = self.add(value_past, current_value)
                # Update key_present and value_present for state update
                key_present = key
                value_present = value
                attention_mask = F.reshape(self.attention_mask, (self.seq_length, self.seq_length, 1, 1))

        layer_present = (key_present, value_present)
        # multi head attention considering attention mask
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
        Outputs:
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

        Output:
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
        Outputs:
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
        score = P.Cast()(score, self.softmax_dtype)

        # for input size of (bs, 1) namely the second graph, the shape of attention_mask matrix should be
        # (bs, 1, 1, seq_length)
        if self.use_past and not self.is_first_iteration:
            # Calculate the current total token
            current_index = self.reducesum(F.cast(self.not_equal(self.slice(key, (0, 0, 0, 0),
                                                                            (F.shape(query)[0], 1, 1, self.seq_length),
                                                                            (1, 1, 1, 1)),
                                                                 0), mstype.float32), (1, 2, 3))
            # Get the precise position index
            index = self.sub1(F.cast(current_index, mstype.int32), 1)
            index = F.reshape(index, (-1, 1, 1))
            # Calculate the attention_mask matrix via the position index
            attention_mask = F.cast(self.tensor_le(self.range, index), mstype.int32)
            attention_mask = self.expand_dims(attention_mask, 2)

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
    r"""
    Transformer Encoder Layer.

    Args:
        hidden_size(int): The hidden size of the input.
        ffn_hidden_size(int): The hidden size of bottleneck in the feedforward layer.
        num_heads(int): The number of the heads.
        hidden_dropout_rate(float): The dropout rate of the final output of the layer. Default:0.1
        attention_dropout_rate(float): The dropout rate of the attention scores. Default:0.1
        post_layernorm_residual(bool): Do residuals adds before the layernorm. Default False.
        hidden_act(str): The activation of the internal feedforward layer. Default 'gelu'.
        parallel_config(ParallelConfig): The parallel configure.
    Inputs:
        x: Tensor, shape should be [batch_size, seq_length, hidden_size]
        input_mask: Tensor, attention mask with shape [batch_size, 1, seq_length, seq_length]
        layer_past: the past the feature map.
    Outputs:
        output: Tensor, the output logit of this layer
        layer_present: Tensor, the feature map of current layer

    Supported Platforms:
        ``Ascend`` ``GPU``
    Examples:
        >>> model = TransformerEncoderLayer(hidden_size=8, ffn_hidden_size=64, seq_length=16,
        ...                                 num_heads=2)
        >>> encoder_input_value = Tensor(np.ones((2, 16, 8)), dtype.float32)
        >>> encoder_input_mask = Tensor(np.ones((2, 1, 16, 16)), dtype.float16)
        >>> model(encoder_input_value, encoder_input_value)
    """

    def __init__(self,
                 batch_size,
                 hidden_size,
                 ffn_hidden_size,
                 num_heads,
                 seq_length,
                 attention_dropout_rate=0.1,
                 hidden_dropout_rate=0.1,
                 post_layernorm_residual=False,
                 layernorm_compute_type=mstype.float32,
                 softmax_comptue_type=mstype.float32,
                 param_init_type=mstype.float32,
                 hidden_act='gelu',
                 use_past=False,
                 parallel_config=default_transformer_config):
        super(TransformerEncoderLayer, self).__init__()
        if num_heads % parallel_config.mp != 0:
            raise ValueError(
                f"num heads must be divisibled by the model parallel way {parallel_config.mp}, but found {num_heads}")
        Validator.check_bool(post_layernorm_residual, "post_layernorm_residual")
        if not isinstance(hidden_act, str):
            raise ValueError(f"The hidden_act should be a str type, but found {type(hidden_act)}")
        self.use_past = use_past
        self.layernorm1 = _LayerNorm((hidden_size,)).to_float(layernorm_compute_type)
        self.layernorm1.shard(((parallel_config.dp, 1, 1),))
        self.layernorm2 = _LayerNorm((hidden_size,)).to_float(layernorm_compute_type)
        self.layernorm2.shard(((parallel_config.dp, 1, 1),))

        self.attention = MultiHeadAttention(batch_size=batch_size,
                                            src_seq_length=seq_length,
                                            tgt_seq_length=seq_length,
                                            hidden_size=hidden_size,
                                            num_heads=num_heads,
                                            hidden_dropout_rate=hidden_dropout_rate,
                                            attention_dropout_rate=attention_dropout_rate,
                                            softmax_comptue_type=softmax_comptue_type,
                                            param_init_type=param_init_type,
                                            use_past=use_past,
                                            parallel_config=parallel_config)
        # Feed Forward Network, FFN
        self.output = FeedForward(hidden_size=hidden_size,
                                  dropout_rate=hidden_dropout_rate,
                                  ffn_hidden_size=ffn_hidden_size,
                                  param_init_type=param_init_type,
                                  hidden_act=hidden_act,
                                  parallel_config=parallel_config)
        self.post_layernorm_residual = post_layernorm_residual
        self.add = P.TensorAdd().shard(((parallel_config.dp, 1, 1), (parallel_config.dp, 1, 1)))
        self.dtype = mstype.float16

        if self.use_past:
            # operator used for state reuse
            self.reducesum = P.ReduceSum().shard(((1, 1, 1, 1),))
            self.not_equal = P.NotEqual().shard(((1, 1, 1, 1), ()))
            self.slice = P.StridedSlice().shard(((1, 1, 1, 1),))
            size_per_head = int(hidden_size / num_heads)
            self.key_shape = (batch_size, num_heads, size_per_head, seq_length)
            self.value_shape = (batch_size, num_heads, seq_length, size_per_head)
            # parameters saving key and value states
            self.key_past = Parameter(Tensor(np.zeros(shape=self.key_shape), self.dtype), name="key_past")
            self.value_past = Parameter(Tensor(np.zeros(shape=self.value_shape), self.dtype), name="value_past")
            self.tile = P.Tile().shard(((1, 1),))
            self.mul = P.Mul().shard(((1, 1, 1, 1), (1,)))
            self.assign = P.Assign().shard(((1, 1, 1, 1), (1, 1, 1, 1)))

    def construct(self, x, input_mask, init_reset=True, batch_valid_length=None):
        r"""
        The forward process of the block.
        """
        # [bs, seq_length, embedding_size]
        input_x = self.layernorm1(x)
        input_x = F.cast(input_x, self.dtype)

        # indicate whether reset saved states
        key_reset = None
        value_reset = None

        if self.use_past:
            # reset states, init_reset True for reuse and False for reset
            key_reset = self.assign(self.key_past, self.mul(self.key_past, F.cast(init_reset, self.dtype)))
            value_reset = self.assign(self.value_past, self.mul(self.value_past, F.cast(init_reset, self.dtype)))
            # add dependency for desired execution order
            input_x = F.depend(input_x, key_reset)
            input_x = F.depend(input_x, value_reset)

        attention, layer_present = self.attention(input_x, input_x, input_mask,
                                                  self.key_past, self.value_past, batch_valid_length)
        # For post-layernorm the inputs for residual path are output of self-attention and output of layernorm
        if self.post_layernorm_residual:
            x = self.add(input_x, attention)
        # For pre-layernorm the inputs for residual path are output of self-attention and input of this layer
        else:
            x = self.add(x, attention)

        output_x = self.layernorm2(x)
        output_x = F.cast(output_x, self.dtype)
        mlp_logit = self.output(output_x)

        value_update = None
        key_update = None
        if self.use_past:
            # current key and value
            key_present, value_present = layer_present
            # update key and value calculated this step
            key_update = self.assign(self.key_past, key_present)
            value_update = self.assign(self.value_past, value_present)
            # add dependency for desired execution order
            key_update = F.depend(key_update, key_reset)
            value_update = F.depend(value_update, value_reset)

        # add dependency for desired execution order
        mlp_logit = F.depend(mlp_logit, value_update)
        mlp_logit = F.depend(mlp_logit, key_update)

        if self.post_layernorm_residual:
            output = self.add(output_x, mlp_logit)
        else:
            output = self.add(x, mlp_logit)
        return output, layer_present


class TransformerDecoderLayer(Cell):
    r"""
    Transformer Decoder Layer.

    Args:
        hidden_size(int): The hidden size of the input.
        ffn_hidden_size(int): The hidden size of bottleneck in the feedforward layer.
        num_heads(int): The number of the heads.
        hidden_dropout_rate(float): The dropout rate of the final output of the layer. Default:0.1
        attention_dropout_rate(float): The dropout rate of the attention scores. Default:0.1
        post_layernorm_residual(bool): Do residuals adds before the layernorm. Default False.
        hidden_act(str): The activation of the internal feedforward layer. Default 'gelu'.
        parallel_config(ParallelConfig): The parallel configure.
    Inputs:
        hidden_stats: the input tensor with shape [batch_size, seq_length, hidden_size]
        decoder_mask: the attention mask for decoder with shape [batch_size, 1, seq_length, seq_length]
        encoder_output: the output of the encoder with shape [batch_size, seq_length, hidden_size]
        memory_mask: the memory mask of the cross attention with shape [batch, 1, tgt_seq_length, src_seq_length]
         where tgt_seq_length is the length of the decoder.
        layer_past: the past the feature map.
    Outputs:
        output: Tensor, the output logit of this layer. The shape is [batch, seq_length, hidden_size]
        layer_present: Tensor, the feature map of current layer
    Supported Platforms:
        ``Ascend`` ``GPU``
    Examples:
        >>> model = TransformerDecoderLayer(hidden_size=64, ffn_hidden_size=64, num_heads=2, seq_length=10)
        >>> encoder_input_value = Tensor(np.ones((2, 20, 64)), dtype.float32)
        >>> decoder_input_value = Tensor(np.ones((2, 10, 64)), dtype.float32)
        >>> decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), dtype.float16)
        >>> memory_mask = Tensor(np.ones((2, 1, 10, 20)), dtype.float16)
        >>> model(decoder_input_value, decoder_input_mask, encoder_input_value, memory_mask)
    """

    def __init__(self,hidden_size,
                 ffn_hidden_size,
                 num_heads,
                 batch_size,
                 src_seq_length,
                 tgt_seq_length,
                 attention_dropout_rate=0.1,
                 hidden_dropout_rate=0.1,
                 post_layernorm_residual=False,
                 use_past=False,
                 layernorm_compute_type=mstype.float32,
                 softmax_comptue_type=mstype.float32,
                 param_init_type=mstype.float32,
                 hidden_act='gelu',
                 parallel_config=default_parallel_config):
        super(TransformerDecoderLayer, self).__init__()
        self.batch_size = batch_size
        self.use_past = use_past
        self.softmax_comptue_type = softmax_comptue_type
        if num_heads % parallel_config.mp != 0:
            raise ValueError(
                f"num heads must be divisibled by the model parallel way {parallel_config.mp}, but found {num_heads}")
        Validator.check_bool(post_layernorm_residual, "post_layernorm_residual")
        if not isinstance(hidden_act, str):
            raise ValueError(f"The hidden_act should be a str type, but found {type(hidden_act)}")

        self.layernorm1 = _LayerNorm((hidden_size,), parallel_config.dp).to_float(layernorm_compute_type)
        self.layernorm1.shard(((parallel_config.dp, 1, 1),))
        self.layernorm2 = _LayerNorm((hidden_size,), parallel_config.dp).to_float(layernorm_compute_type)
        self.layernorm2.shard(((parallel_config.dp, 1, 1),))

        self.attention = MultiHeadAttention(hidden_size=hidden_size,
                                            num_heads=num_heads,
                                            batch_size=batch_size,
                                            src_seq_length=tgt_seq_length,
                                            tgt_seq_length=tgt_seq_length,
                                            hidden_dropout_rate=hidden_dropout_rate,
                                            attention_dropout_rate=attention_dropout_rate,
                                            use_past=use_past,
                                            softmax_comptue_type=softmax_comptue_type,
                                            param_init_type=param_init_type,
                                            parallel_config=parallel_config)
        # Cross attention with the output of encoder as memory tensor
        self.cross_attention = MultiHeadAttention(hidden_size=hidden_size,
                                                  num_heads=num_heads,
                                                  batch_size=batch_size,
                                                  src_seq_length=src_seq_length,
                                                  tgt_seq_length=tgt_seq_length,
                                                  hidden_dropout_rate=hidden_dropout_rate,
                                                  attention_dropout_rate=attention_dropout_rate,
                                                  softmax_comptue_type=softmax_comptue_type,
                                                  use_past=use_past,
                                                  param_init_type=param_init_type,
                                                  parallel_config=parallel_config)
        self.cross_attention_layernorm = _LayerNorm((hidden_size,), parallel_config.dp).to_float(layernorm_compute_type)
        self.cross_attention_layernorm.shard(((parallel_config.dp, 1, 1),))

        # Feed Forward Network, FFN
        self.output = FeedForward(hidden_size=hidden_size,
                                  dropout_rate=hidden_dropout_rate,
                                  ffn_hidden_size=ffn_hidden_size,
                                  hidden_act=hidden_act,
                                  param_init_type=param_init_type,
                                  parallel_config=parallel_config)
        self.post_layernorm_residual = post_layernorm_residual
        self.add = P.TensorAdd().shard(((parallel_config.dp, 1, 1), (parallel_config.dp, 1, 1)))
        self.dtype = mstype.float16
        if self.use_past:
            # operator used for state reuse
            self.reducesum = P.ReduceSum().shard(((1, 1, 1, 1),))
            self.not_equal = P.NotEqual().shard(((1, 1, 1, 1), ()))
            self.slice = P.StridedSlice().shard(((1, 1, 1, 1),))
            size_per_head = int(hidden_size / num_heads)
            self.key_shape = (batch_size, num_heads, size_per_head, src_seq_length)
            self.value_shape = (batch_size, num_heads, src_seq_length, size_per_head)
            # parameters saving key and value states
            self.key_past = Parameter(Tensor(np.zeros(shape=self.key_shape), self.dtype), name="key_past")
            self.value_past = Parameter(Tensor(np.zeros(shape=self.value_shape), self.dtype), name="value_past")
            self.tile = P.Tile().shard(((1, 1),))
            self.mul = P.Mul().shard(((1, 1, 1, 1), (1,)))
            self.assign = P.Assign().shard(((1, 1, 1, 1), (1, 1, 1, 1)))

    def construct(self, hidden_stats,
                  decoder_mask,
                  encoder_output=None,
                  memory_mask=None,
                  init_reset=True, batch_valid_length=None):
        r"""
        The forward process of the block.
        """
        # [bs, seq_length, embedding_size]
        input_x = self.layernorm1(hidden_stats)
        input_x = F.cast(input_x, self.dtype)

        # indicate whether reset saved states
        key_reset = None
        value_reset = None
        if self.use_past:
            # reset states, init_reset True for reuse and False for reset
            key_reset = self.assign(self.key_past, self.mul(self.key_past, F.cast(init_reset, self.dtype)))
            value_reset = self.assign(self.value_past, self.mul(self.value_past, F.cast(init_reset, self.dtype)))
            # add dependency for desired execution order
            input_x = F.depend(input_x, key_reset)
            input_x = F.depend(input_x, value_reset)

        attention, layer_present = self.attention(input_x, input_x, decoder_mask, self.key_past,
                                                  self.value_past, batch_valid_length)
        # For post-layernorm the inputs for residual path are output of self-attention and output of layernorm
        if self.post_layernorm_residual:
            x = self.add(input_x, attention)
        # For pre-layernorm the inputs for residual path are output of self-attention and input of this layer
        else:
            x = self.add(hidden_stats, attention)

        middle_output = None
        if encoder_output is not None:
            middle_output = self.cross_attention_layernorm(x)
            middle_output = F.cast(middle_output, self.dtype)
            cross_attn_output, layer_present = self.cross_attention(middle_output, encoder_output,
                                                                    memory_mask, self.key_past,
                                                                    self.value_past, batch_valid_length)
            if self.post_layernorm_residual:
                x = self.add(middle_output, cross_attn_output)
            else:
                x = self.add(x, cross_attn_output)

        output_x = self.layernorm2(x)
        output_x = F.cast(output_x, self.dtype)
        mlp_logit = self.output(output_x)

        value_update = None
        key_update = None
        if self.use_past:
            # current key and value
            key_present, value_present = layer_present
            # update key and value calculated this step
            key_update = self.assign(self.key_past, key_present)
            value_update = self.assign(self.value_past, value_present)
            # add dependency for desired execution order
            key_update = F.depend(key_update, key_reset)
            value_update = F.depend(value_update, value_reset)

        # add dependency for desired execution order
        mlp_logit = F.depend(mlp_logit, value_update)
        mlp_logit = F.depend(mlp_logit, key_update)

        if self.post_layernorm_residual:
            output = self.add(output_x, mlp_logit)
        else:
            output = self.add(x, mlp_logit)
        return output, layer_present


def _get_lambda_func(total_layer=None):
    r"""
        A wrapper function of specifying pipeline stage and gradient aggregation fusion. If the total layer
        is not None, for example, set in the transformer model, the pipeline stage setting function will be
        `(layer_id + 0) // (total_layers / parallel_config.pp)` for the encoder and, `(layer_id + offset) //
        (total_layers / parallel_config.pp)` for the decoder, where `offset` is the layers in the encoder.
    """

    def _set_parallel_configure_for_layer(network, layer_id, offset, parallel_config, layers):
        r"""
            Default setting for the pipeline is: `(layer_id + offset) // (layers / pipeline_stage)`.

            Args:
                network(Cell): Represents the transformer block
                layer_id(int): Means the layer index for the current module, counts from zero.
                offset(int): Means the layer_index needs a offset, if there are other modules in the net.
                layers(int): The total layers used for the model.
        """
        # override the layers
        if total_layer:
            layers = total_layer
        # Used for the pipeline's stages setting
        if layers < parallel_config.pp:
            raise ValueError(f"layers {layers} must be larger than pipeline stage {parallel_config.pp}")

        pp_dis = max(int(layers / parallel_config.pp), 1)
        # the pipeline stage must be in [0, parallel_config.pp - 1]
        pp_id = min((layer_id + offset) // pp_dis, parallel_config.pp - 1)
        network.pipeline_stage = pp_id
        logger.info(f"pipeline stage id is {pp_id}")

        # Used for optimizer's fusion tag
        dis = max(int(layers / parallel_config.gradient_aggregation_group), 1)
        network.set_comm_fusion(int((layer_id + offset) / dis) + 1)
        # Used for enabling recomputation of the block
        if parallel_config.recompute:
            network.recompute()

    return _set_parallel_configure_for_layer


class TransformerEncoder(Cell):
    r"""
    Transformer Encoder module with multi-layer stacled of `TransformerEncoderLayer`.

    Args:
        num_layers(int): The layers of the `TransformerEncoderLayer`
        hidden_size(int): The hidden size of the input.
        ffn_hidden_size(int): The hidden size of bottleneck in the feedforward layer.
        seq_length(int): The seq_length of the input tensor.
        num_heads(int): The number of the heads.
        hidden_dropout_rate(float): The dropout rate of the final output of the layer. Default:0.1
        attention_dropout_rate(float): The dropout rate of the attention scores. Default:0.1
        post_layernorm_residual(bool): Do residuals adds before the layernorm. Default False.
        hidden_act(str): The activation of the internal feedforward layer. Default 'gelu'.
        lambda_func: A function can specific the fusion index, pipeline stages and recompute attribute. If the user
            wants to specific the pipeline stage and gradient aggregation fusion, the user can pass a function
            that accepts `network`, `layer_id`, `offset`, `parallel_config`, `layers`. The `network(Cell)`
            represents the transformer block, `layer_id(int)` means the layer index for the current module, counts from
            zero, `offset(int)` means the layer_index needs a offset, if there are other modules in the net. The
            default setting for the pipeline is: `(layer_id + offset) // (layers / pipeline_stage)`.
        offset(int): The initial layer index for the `decoder`. Used for setting the fusion id and stage id, to not
            overlap with the encoder layer.
        parallel_config(TransformerParallelConfig): The parallel configure.
    Inputs:
        hidden_states: Tensor, shape should be [batch_size, seq_length, hidden_size]
        attention_mask: Tensor, attention mask with shape [batch_size, 1, seq_length, seq_length]
        layer_past: the past the feature map.
    Outputs:
        output: Tensor, the output logit of this layer
        layer_present: Tensor, the feature map of current layer

    Supported Platforms:
        ``Ascend`` ``GPU``

    Examples:
        >>> model = TransformerEncoder(num_layers=2, hidden_size=8, ffn_hidden_size=64, seq_length=16,
        ...                            num_heads=2)
        >>> encoder_input_value = Tensor(np.ones((2, 16, 8)), dtype.float32)
        >>> encoder_input_mask = Tensor(np.ones((2, 1, 16, 16)), dtype.float16)
        >>> model(encoder_input_value, encoder_input_mask)
    """

    def __init__(self,
                 batch_size,
                 num_layers,
                 hidden_size,
                 ffn_hidden_size,
                 seq_length,
                 num_heads,
                 attention_dropout_rate=0.1,
                 hidden_dropout_rate=0.1,
                 hidden_act='gelu',
                 post_layernorm_residual=False,
                 layernorm_compute_type=mstype.float32,
                 softmax_comptue_type=mstype.float32,
                 param_init_type=mstype.float32,
                 lambda_func=None,
                 offset=0,
                 use_past=False,
                 parallel_config=default_transformer_config):
        super(TransformerEncoder, self).__init__()
        Validator.check_positive_int(num_layers, "num_layers")
        Validator.check_non_negative_int(offset, "offset")
        if num_heads % parallel_config.mp != 0:
            raise ValueError(
                f"num heads must be divisibled by the model parallel way {parallel_config.mp}, but found {num_heads}")
        Validator.check_bool(post_layernorm_residual, "post_layernorm_residual")
        if not isinstance(hidden_act, str):
            raise ValueError(f"The hidden_act should be a str type, but found {type(hidden_act)}")

        self.num_layers = num_layers
        self.blocks = nn.CellList()
        for i in range(num_layers):
            block = TransformerEncoderLayer(hidden_size=hidden_size,
                                            batch_size=batch_size,
                                            ffn_hidden_size=ffn_hidden_size,
                                            seq_length=seq_length,
                                            attention_dropout_rate=attention_dropout_rate,
                                            hidden_dropout_rate=hidden_dropout_rate,
                                            layernorm_compute_type=layernorm_compute_type,
                                            softmax_comptue_type=softmax_comptue_type,
                                            num_heads=num_heads,
                                            hidden_act=hidden_act,
                                            post_layernorm_residual=post_layernorm_residual,
                                            param_init_type=param_init_type,
                                            use_past=use_past,
                                            parallel_config=parallel_config)
            # If the user doesn't pass the fusion function, use the default one
            if not lambda_func:
                lambda_func = _get_lambda_func()

            lambda_func(block, layer_id=i, layers=num_layers,
                        offset=offset, parallel_config=parallel_config)
            self.blocks.append(block)

    def construct(self, hidden_states, attention_mask, init_reset=True, batch_valid_length=None):
        r"""
        The forward process of the block.
        """
        present_layer = ()
        for i in range(self.num_layers):
            hidden_states, present = self.blocks[i](hidden_states,
                                                    attention_mask,
                                                    init_reset,
                                                    batch_valid_length)
            present_layer = present_layer + (present,)

        return hidden_states, present_layer


class TransformerDecoder(Cell):
    r"""
    Transformer Decoder module with multi-layer stacled of `TransformerEncoderLayer`.

    Args:
        num_layers(int): The layers of the `TransformerEncoderLayer`.
        hidden_size(int): The hidden size of the input.
        ffn_hidden_size(int): The hidden size of bottleneck in the feedforward layer.
        seq_length(int): The seq_length of the input tensor.
        num_heads(int): The number of the heads.
        hidden_dropout_rate(float): The dropout rate of the final output of the layer. Default:0.1
        attention_dropout_rate(float): The dropout rate of the attention scores. Default:0.1
        post_layernorm_residual(bool): Do residuals adds before the layernorm. Default False.
        hidden_act(str): The activation of the internal feedforward layer. Default 'gelu'.
        offset(int): The initial layer index for the `decoder`. Used for setting the fusion id and stage id, to not
            overlap with the encoder layer.
        lambda_func: A function can specific the fusion index, pipeline stages and recompute attribute. If the user
            wants to specific the pipeline stage and gradient aggregation fusion, the user can pass a function
            that accepts `network`, `layer_id`, `offset`, `parallel_config`, `layers`. The `network(Cell)`
            represents the transformer block, `layer_id(int)` means the layer index for the current module, counts from
            zero, `offset(int)` means the layer_index needs a offset, if there are other modules in the net. The
            default setting for the pipeline is: `(layer_id + offset) // (layers / pipeline_stage)`.
            Default: None
        parallel_config(TransformerParallelConfig): The parallel configure.

    Inputs:
        hidden_stats: the input tensor with shape [batch_size, seq_length, hidden_size]
        attention_mask: the attention mask for decoder with shape [batch_size, 1, seq_length, seq_length]
        encoder_output: the output of the encoder with shape [batch_size, seq_length, hidden_size]
        memory_mask: the memory mask of the cross attention with shape [batch, 1, tgt_seq_length, src_seq_length]
         where tgt_seq_length is the length of the decoder. the output of the encoder with shape
         [batch_size, seq_length, hidden_size],
        layer_past: the past the feature map.
    Outputs:
        output: Tensor, the output logit of this layer
        layer_present: Tensor, the feature map of current layer
    Supported Platforms:
        ``Ascend`` ``GPU``
    Examples:
        >>> model = TransformerDecoder(num_layers=1, hidden_size=64, ffn_hidden_size=64, num_heads=2, seq_length=10)
        >>> encoder_input_value = Tensor(np.ones((2, 20, 64)), dtype.float32)
        >>> decoder_input_value = Tensor(np.ones((2, 10, 64)), dtype.float32)
        >>> decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), dtype.float16)
        >>> memory_mask = Tensor(np.ones((2, 1, 10, 20)), dtype.float16)
        >>> model(decoder_input_value, decoder_input_mask, encoder_input_value, memory_mask)

    """

    def __init__(self,
                 num_layers,
                 batch_size,
                 hidden_size,
                 ffn_hidden_size,
                 src_seq_length,
                 tgt_seq_length,
                 num_heads,
                 attention_dropout_rate=0.1,
                 hidden_dropout_rate=0.1,
                 post_layernorm_residual=False,
                 layernorm_compute_type=mstype.float32,
                 softmax_comptue_type=mstype.float32,
                 param_init_type=mstype.float32,
                 hidden_act='gelu',
                 lambda_func=None,
                 use_past=False,
                 offset=0,
                 parallel_config=default_transformer_config):
        super(TransformerDecoder, self).__init__()
        Validator.check_positive_int(num_layers, "num_layers")
        Validator.check_non_negative_int(offset, "offset")
        if num_heads % parallel_config.mp != 0:
            raise ValueError(
                f"num heads must be divisibled by the model parallel way {parallel_config.mp}, but found {num_heads}")
        Validator.check_bool(post_layernorm_residual, "post_layernorm_residual")
        if not isinstance(hidden_act, str):
            raise ValueError(f"The hidden_act should be a str type, but found {type(hidden_act)}")

        self.num_layers = num_layers
        self.blocks = nn.CellList()
        for i in range(num_layers):
            block = TransformerDecoderLayer(hidden_size=hidden_size,
                                            batch_size=batch_size,
                                            ffn_hidden_size=ffn_hidden_size,
                                            src_seq_length=src_seq_length,
                                            tgt_seq_length=tgt_seq_length,
                                            attention_dropout_rate=attention_dropout_rate,
                                            hidden_dropout_rate=hidden_dropout_rate,
                                            num_heads=num_heads,
                                            layernorm_compute_type=layernorm_compute_type,
                                            softmax_comptue_type=softmax_comptue_type,
                                            hidden_act=hidden_act,
                                            use_past=use_past,
                                            param_init_type=param_init_type,
                                            post_layernorm_residual=post_layernorm_residual,
                                            parallel_config=parallel_config.get_parallel_config())
            # If the user doesn't pass the fusion function, use the default one
            if not lambda_func:
                lambda_func = _get_lambda_func()

            lambda_func(block, layer_id=i, layers=num_layers,
                        offset=offset, parallel_config=parallel_config)

            self.blocks.append(block)

    def construct(self, hidden_states, attention_mask, encoder_output=None, memory_mask=None,
                  init_reset=True, batch_valid_length=None):
        r"""
        The forward process of the block.
        """
        present_layer = ()
        # Loop through each self-attention layer
        for i in range(self.num_layers):
            hidden_states, present = self.blocks[i](hidden_states,
                                                    attention_mask,
                                                    encoder_output,
                                                    init_reset,
                                                    batch_valid_length)
            present_layer = present_layer + (present,)

        return hidden_states, present_layer


class Transformer(Cell):
    r"""
    Transformer module. The difference is the module use the residual addition before the layernormalization. And the
    defualt hidden act is `gelu`.
     The detials can be found in `Attention is all you need
    <https://arxiv.org/pdf/1706.03762v5.pdf>`.


    .. warning::
        This is an experimental interface that is subject to change and/or deletion.

    Args:
        encoder_layers(int): The layers of the `TransformerEncoderLayer`.
        decoder_layers(int): The layers of the `TransformerDecoderLayer`.
        hidden_size(int): The hidden size of the input.
        ffn_hidden_size(int): The hidden size of bottleneck in the feedforward layer.
        src_seq_length(int): The seq_length of the encoder's input tensor.
        tgt_seq_length(int): The seq_length of the decoder's input tensor.
        num_heads(int): The number of the heads.
        hidden_dropout_rate(float): The dropout rate of the final output of the layer. Default:0.1
        attention_dropout_rate(float): The dropout rate of the attention scores. Default:0.1
        post_layernorm_residual(bool): Do residuals adds before the layernorm. Default False.
        hidden_act(str): The activation of the internal feedforward layer. Default 'gelu'.
        lambda_func: A function can specific the fusion index, pipeline stages and recompute attribute. If the user
            wants to specific the pipeline stage and gradient aggregation fusion, the user can pass a function
            that accepts `network`, `layer_id`, `offset`, `parallel_config`, `layers`. The `network(Cell)`
            represents the transformer block, `layer_id(int)` means the layer index for the current module, counts from
            zero, `offset(int)` means the layer_index needs a offset, if there are other modules in the net. The
            default setting for the pipeline is: `(layer_id + offset) // ((encoder_layers + decoder_length)
            / pipeline_stage)`.
        parallel_config(TransformerParallelConfig): The parallel configure. Default 'default_transformer_config'
    Inputs:
        encoder_inputs: the input tensor with shape [batch_size, seq_length, hidden_size].
        encoder_masks: the attention mask for decoder with shape [batch_size, 1, seq_length, seq_length].
        decoder_inputs: the output of the encoder with shape [batch_size, seq_length, hidden_size], this can be none if
            the decoder layer is 0.
        decoder_masks: the attention mask for decoder with shape [batch_size, 1, seq_length, seq_length]
        memory_mask: the memory mask of the cross attention with shape [batch, 1, tgt_seq_length, src_seq_length]
         where tgt_seq_length is the length of the decoder. the output of the encoder with shape [batch_size,
         seq_length, hidden_size], this can be none if the decoder layer is 0.
    Outputs:
        output: Tensor, the output logit of this layer
        layer_present: Tensor, the feature map of current layer
    Supported Platforms:
        ``Ascend`` ``GPU``
    Examples:
        >>> model = Transformer(encoder_layers=1, decoder_layers=2, hidden_size=64, ffn_hidden_size=64,
        ...      src_seq_length=20, tgt_seq_length=20)
        >>> encoder_input_value = Tensor(np.ones((2, 20, 64)), dtype.float32)
        >>> encoder_input_mask = Tensor(np.ones((2, 1, 20, 20)), dtype.float16)
        >>> decoder_input_value = Tensor(np.ones((2, 10, 64)), dtype.float32)
        >>> decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), dtype.float16)
        >>> memory_mask = Tensor(np.ones((2, 1, 10, 20)), dtype.float16)
        >>> model(encoder_input_value, encoder_input_mask, decoder_input_value, decoder_input_mask,
        ...              memory_mask)
    """

    def __init__(self,
                 hidden_size,
                 batch_size,
                 ffn_hidden_size,
                 src_seq_length,
                 tgt_seq_length,
                 encoder_layers=3,
                 decoder_layers=3,
                 num_heads=2,
                 attention_dropout_rate=0.1,
                 hidden_dropout_rate=0.1,
                 hidden_act='gelu',
                 post_layernorm_residual=False,
                 layernorm_compute_type=mstype.float32,
                 softmax_comptue_type=mstype.float32,
                 param_init_type=mstype.float32,
                 lambda_func=None,
                 use_past=False,
                 parallel_config=default_transformer_config):
        super(Transformer, self).__init__()

        if encoder_layers <= 0 and decoder_layers > 0:
            raise ValueError(f"Transformer doest support encoder layer {encoder_layers} and decoder"
                             f"layer {decoder_layers}, please use TransformerDecoder")
        # The shard setting of Transformer is set within the class StackedTransformer
        if not lambda_func:
            lambda_func = _get_lambda_func(total_layer=encoder_layers + decoder_layers)

        if encoder_layers > 0:
            self.encoder = TransformerEncoder(num_layers=encoder_layers,
                                              batch_size=batch_size,
                                              hidden_size=hidden_size,
                                              ffn_hidden_size=ffn_hidden_size,
                                              num_heads=num_heads,
                                              seq_length=src_seq_length,
                                              attention_dropout_rate=attention_dropout_rate,
                                              hidden_dropout_rate=hidden_dropout_rate,
                                              hidden_act=hidden_act,
                                              layernorm_compute_type=layernorm_compute_type,
                                              softmax_comptue_type=softmax_comptue_type,
                                              post_layernorm_residual=post_layernorm_residual,
                                              param_init_type=param_init_type,
                                              lambda_func=lambda_func,
                                              use_past=use_past,
                                              parallel_config=parallel_config)
        else:
            self.encoder = None

        # Offset is needed as the encoder has consumed some flags.
        # so the decoder need to increase the flags based on the encoder layer
        if decoder_layers > 0:
            self.decoder = TransformerDecoder(num_layers=decoder_layers,
                                              batch_size=batch_size,
                                              hidden_size=hidden_size,
                                              ffn_hidden_size=ffn_hidden_size,
                                              num_heads=num_heads,
                                              src_seq_length=src_seq_length,
                                              tgt_seq_length=tgt_seq_length,
                                              attention_dropout_rate=attention_dropout_rate,
                                              hidden_dropout_rate=hidden_dropout_rate,
                                              hidden_act=hidden_act,
                                              post_layernorm_residual=post_layernorm_residual,
                                              layernorm_compute_type=layernorm_compute_type,
                                              softmax_comptue_type=softmax_comptue_type,
                                              lambda_func=lambda_func,
                                              use_past=use_past,
                                              param_init_type=param_init_type,
                                              offset=encoder_layers,
                                              parallel_config=parallel_config)
        else:
            self.decoder = None

    def construct(self, encoder_inputs,
                  encoder_masks,
                  decoder_inputs=None,
                  decoder_masks=None,
                  memory_mask=None,
                  init_reset=True,
                  batch_valid_length=None):

        encoder_output = None
        output = None
        encoder_layer_present = None
        decoder_layer_present = None
        if self.encoder is not None:
            encoder_output, encoder_layer_present = self.encoder(encoder_inputs, encoder_masks, init_reset,
                                                                 batch_valid_length)
            output = encoder_output

        if self.decoder is not None:
            # decoder mask can be created outside of the model
            decoder_output, decoder_layer_present = self.decoder(decoder_inputs,
                                                                 decoder_masks,
                                                                 encoder_output,
                                                                 memory_mask, init_reset,
                                                                 batch_valid_length)
            output = decoder_output
        return output, encoder_layer_present, decoder_layer_present
