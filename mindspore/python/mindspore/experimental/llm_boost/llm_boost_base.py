import json
import mindspore as ms
import numpy as np
from mindspore import Tensor, nn
from mindspore import ops
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype

from mindspore.common.parameter import Parameter
from mindspore.experimental.llm_boost.utils import get_real_rank, get_real_group_size
from mindspore.common.initializer import Zero


class AttentionMask:
    def __init__(self, atten_mask):
        super().__init__()
        self._seq_len_cached = 0
        self.atten_mask_cache = atten_mask

    @classmethod
    def static(cls, max_seq_len, dtype=mstype.float16):
        bias_cache = Tensor(np.tril(np.ones((max_seq_len, max_seq_len), dtype=np.bool_))).reshape(max_seq_len,
                                                                                                  max_seq_len)
        bias_cache = ~bias_cache
        if dtype == mstype.float16:
            mask_value = Tensor(np.finfo(np.float32).min, mstype.float16)
        else:
            mask_value = Tensor(1)
        attn_mask = ops.masked_fill(Tensor(np.zeros(
            (max_seq_len, max_seq_len)), dtype=mstype.float16), bias_cache, mask_value)
        return cls(attn_mask)

    def update_attn_cache(self, dtype, seqlen):
        # Reset the tables if the sequence length has changed,
        # or if we're on a new device (possibly due to tracing for instance)
        if seqlen > self._seq_len_cached:
            self._seq_len_cached = seqlen
            bias_cache = Tensor(
                np.tril(np.ones((seqlen, seqlen), dtype=np.bool_))).reshape(seqlen, seqlen)
            bias_cache = ~bias_cache
            if dtype == mstype.float16:
                mask_value = Tensor(np.finfo(np.float32).min, mstype.float16)
            else:
                mask_value = 1
            mask_atten_cache = ops.masked_fill(Tensor(
                np.zeros((seqlen, seqlen)), dtype=mstype.float16), bias_cache, mask_value)
            self.atten_mask_cache = mask_atten_cache

    def get_attn_mask(self, max_s: int, dtype: mstype):
        self.update_attn_cache(dtype, max_s)
        return self.atten_mask_cache[:max_s, :max_s]


class LlmBoostBase(nn.Cell):

    def __init__(self, config):
        super().__init__()
        self.is_first_iteration = False
        self.config = config
        self.dtype = config.compute_dtype
        self.num_heads = config.num_heads
        self.num_kv_heads = config.n_kv_heads if config.n_kv_heads else self.num_heads
        self.num_layers = config.num_layers
        self.n_kv_heads = config.n_kv_heads if config.n_kv_heads else config.num_heads

        self.head_dim = config.hidden_size // self.num_heads
        self.in_tensor_length = 13
        self.total_head_nums = config.hidden_size // self.head_dim
        self.acl_encoder_operation_inputs = [None] * self.in_tensor_length
        self.acl_decoder_operation_inputs = [None] * self.in_tensor_length

        self.placeholder = ms.Tensor(np.zeros(1), dtype=self.dtype)
        self.lm_head_indices_fake = ms.Tensor([0], dtype=mstype.int64)

        self.position_embedding_type = "ROPE"
        self.add_norm_enable = True
        self.max_decode_length = self.config.max_decode_length
        self.attn_mask = AttentionMask.static(
            self.max_decode_length, dtype=self.dtype)

        self.cast = P.Cast()

        self.kv_quant = None
        self.rank_id = get_real_rank()
        self.device_num = get_real_group_size()
        self.reshape = P.Reshape()
        self.cast = P.Cast()

    def set_weights(self, ascend_weight):
        self.atb_encoder_operation.set_weights(ascend_weight)
        self.atb_decoder_operation.set_weights(ascend_weight)

    def init(self):
        # 设置模型参数
        coder_param = {
            "rmsNormEps": self.config.rms_norm_eps,
            "numAttentionHeadsPerRank": self.config.num_heads // self.device_num,
            "hiddenSizePerAttentionHead": self.head_dim,
            "numHiddenLayers": self.num_layers,
            "numKeyValueHeadsPerRank": self.n_kv_heads // self.device_num,
            "skipWordEmbedding": False,
            "isFA": False,
            "isBF16": self.dtype == mstype.bfloat16,
            "packQuantType": [[1, 1] for _ in range(self.num_layers)],
            "linearQuantType": [[0, -1, -1, 0, 0, -1, 0] for _ in range(self.num_layers)],
            "linearTransposeType": [[1, -1, -1, 1, 1, -1, 1] for i in range(self.num_layers)],
            "isEmbeddingParallel": False,
            "isLmHeadParallel": self.config.parallel_config.vocab_emb_dp == False,
            "lmHeadTransposeType": 1,
            "supportSwiGLU": True,
            "kvQuant": self.kv_quant is not None,
            "rank": self.rank_id,
            "worldSize": self.device_num,
            "backend": "lccl",
            "rankTableFile": "",
            "positionEmbeddingType": self.position_embedding_type,
            "hiddenSize": self.config.hidden_size,
            "gemma": False,
            "enableAddNorm": True,
            "supportCompressHead": False,
            # "supportLora": False,
        }
        encoder_param = {
            **coder_param, "isPrefill": True,
            "supportLcoc": True,
            "supportSpeculate": False,
            "skipWordEmbedding": False
        }
        decoder_param = {
            **coder_param, "isPrefill": False, "supportLcoc": False,
            "supportSpeculate": False
        }
        self.atb_encoder_operation.init(json.dumps({**encoder_param}))
        self.atb_decoder_operation.init(json.dumps({**decoder_param}))

    def set_kv_cache(self):
        kv_shape = (self.config.num_blocks, self.config.block_size,
                    self.num_kv_heads // self.device_num, self.head_dim)
        k_caches = [Parameter(Tensor(
            shape=kv_shape, dtype=self.dtype, init=Zero())) for _ in range(self.num_layers)]
        v_caches = [Parameter(Tensor(
            shape=kv_shape, dtype=self.dtype, init=Zero())) for _ in range(self.num_layers)]

        self.atb_encoder_operation.set_kv_cache(k_caches, v_caches)
        self.atb_decoder_operation.set_kv_cache(k_caches, v_caches)

    def execute_ascend_operator(self,
                                acl_inputs,
                                acl_param):
        if self.is_first_iteration:
            acl_model_out = self.atb_encoder_operation.forward(
                acl_inputs, acl_param)
        else:
            acl_model_out = self.atb_decoder_operation.forward(
                acl_inputs, acl_param)
        acl_hidden_state = acl_model_out[0]
        return acl_hidden_state

    def construct(self, input_ids, position_ids=None, cos_embed=None, sin_embed=None, batch_valid_length=None, block_tables=None, slot_mapping=None, lm_head_indices=None):
        if self.is_first_iteration:
            attention_mask = self.attn_mask.get_attn_mask(
                self.max_decode_length, self.dtype)
        else:
            position_ids = batch_valid_length - 1
            attention_mask = self.placeholder
            lm_head_indices = self.lm_head_indices_fake

        acl_inputs, acl_param = self.prepare_inputs_for_ascend(prefill=self.is_first_iteration, input_ids=input_ids,
                                                               position_ids=position_ids, cos_embed=cos_embed,
                                                               sin_embed=sin_embed, attention_mask=attention_mask,
                                                               block_tables=block_tables, slots=slot_mapping,
                                                               input_lengths=batch_valid_length, lm_head_indices=lm_head_indices)
        logits = self.execute_ascend_operator(acl_inputs, acl_param)

        logits = self.cast(logits, mstype.float32)
        return logits
