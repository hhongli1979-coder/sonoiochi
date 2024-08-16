
import json
import mindspore.common.dtype as mstype
from mindspore import Tensor
from mindspore.experimental.llm_boost.llm_boost_base import LlmBoostBase
from mindspore._c_expression import TransformerBoost


class LlamaBoost(LlmBoostBase):

    def __init__(self, config):
        super().__init__(config)
        self.atb_encoder_operation = TransformerBoost(
            "DEFAULT", "llama_parallel_DecoderModel")
        self.atb_decoder_operation = TransformerBoost(
            "DEFAULT", "llama_parallel_DecoderModel")

    def prepare_inputs_for_ascend(
            self,
            prefill,
            input_ids,
            position_ids,
            cos_embed,
            sin_embed,
            attention_mask,
            block_tables,
            slots,
            input_lengths,
            lm_head_indices=None,
            **kwargs
    ):
        if prefill:
            self.acl_param = json.dumps({
                "seqLen": input_lengths.tolist(),
            })
        else:
            self.acl_param = json.dumps({
                "seqLen": input_lengths.tolist(),
                "qLen": [],
            })
        self.acl_decoder_operation_inputs[0] = Tensor(input_ids, mstype.int64)
        self.acl_decoder_operation_inputs[1] = self.placeholder
        self.acl_decoder_operation_inputs[2] = Tensor(
            position_ids, mstype.int32)
        self.acl_decoder_operation_inputs[3] = cos_embed
        self.acl_decoder_operation_inputs[4] = sin_embed
        self.acl_decoder_operation_inputs[5] = Tensor(attention_mask)
        self.acl_decoder_operation_inputs[6] = Tensor(block_tables)
        self.acl_decoder_operation_inputs[7] = Tensor(slots)
        self.acl_decoder_operation_inputs[8] = self.placeholder
        self.acl_decoder_operation_inputs[9] = self.placeholder
        self.acl_decoder_operation_inputs[10] = self.placeholder
        self.acl_decoder_operation_inputs[11] = Tensor(
            input_lengths, mstype.int32)
        self.acl_decoder_operation_inputs[12] = Tensor(
            lm_head_indices, mstype.int64)
        return self.acl_decoder_operation_inputs, self.acl_param
