/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "plugin/device/ascend/kernel/pyboost/auto_generate/flash_attention_score_grad.h"
#include "plugin/device/ascend/kernel/pyboost/customize/flash_attention_score_grad.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> FlashAttentionScoreGradAscend::Call(const BaseTensorPtr &query_tensor, const BaseTensorPtr &key_tensor, const BaseTensorPtr &value_tensor, const BaseTensorPtr &dy_tensor, const std::optional<BaseTensorPtr> &pse_shift_tensor, const std::optional<BaseTensorPtr> &drop_mask_tensor, const std::optional<BaseTensorPtr> &padding_mask_tensor, const std::optional<BaseTensorPtr> &atten_mask_tensor, const std::optional<BaseTensorPtr> &softmax_max_tensor, const std::optional<BaseTensorPtr> &softmax_sum_tensor, const std::optional<BaseTensorPtr> &softmax_in_tensor, const std::optional<BaseTensorPtr> &attention_in_tensor, const std::optional<ValueTuplePtr> &prefix, const std::optional<ValueTuplePtr> &actual_seq_qlen, const std::optional<ValueTuplePtr> &actual_seq_kvlen, const Int64ImmPtr &head_num, const FP32ImmPtr &keep_prob, const FP32ImmPtr &scale_value, const Int64ImmPtr &pre_tokens, const Int64ImmPtr &next_tokens, const Int64ImmPtr &inner_precise, const Int64ImmPtr &input_layout, const Int64ImmPtr &sparse_mode) {
    ProfileMemoryInfo();
    FlashAttentionScoreGradAscendCustomize(get_op(), query_tensor, key_tensor, value_tensor, dy_tensor, pse_shift_tensor, drop_mask_tensor, padding_mask_tensor, atten_mask_tensor, softmax_max_tensor, softmax_sum_tensor, softmax_in_tensor, attention_in_tensor, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);
    return std::make_tuple(outputs_[0],outputs_[1],outputs_[2],outputs_[3]);
}
MS_REG_PYBOOST_OP(Ascend, FlashAttentionScoreGrad);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
