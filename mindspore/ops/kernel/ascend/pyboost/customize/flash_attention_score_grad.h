/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CALL_FLASH_ATTENTION_SCORE_GRAD_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CALL_FLASH_ATTENTION_SCORE_GRAD_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/flash_attention_score_grad.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class FlashAttentionScoreGradAscend : public pyboost::FlashAttentionScoreGrad {
 public:
  FlashAttentionScoreGradAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : FlashAttentionScoreGrad(std::move(primitive), device_context) {}
  ~FlashAttentionScoreGradAscend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr,
             mindspore::tensor::BaseTensorPtr>
  Call(const mindspore::tensor::BaseTensorPtr &query_tensor, const mindspore::tensor::BaseTensorPtr &key_tensor,
       const mindspore::tensor::BaseTensorPtr &value_tensor, const mindspore::tensor::BaseTensorPtr &dy_tensor,
       const std::optional<mindspore::tensor::BaseTensorPtr> &pse_shift_tensor,
       const std::optional<mindspore::tensor::BaseTensorPtr> &drop_mask_tensor,
       const std::optional<mindspore::tensor::BaseTensorPtr> &padding_mask_tensor,
       const std::optional<mindspore::tensor::BaseTensorPtr> &atten_mask_tensor,
       const std::optional<mindspore::tensor::BaseTensorPtr> &softmax_max_tensor,
       const std::optional<mindspore::tensor::BaseTensorPtr> &softmax_sum_tensor,
       const std::optional<mindspore::tensor::BaseTensorPtr> &softmax_in_tensor,
       const std::optional<mindspore::tensor::BaseTensorPtr> &attention_in_tensor,
       const std::optional<mindspore::ValueTuplePtr> &prefix,
       const std::optional<mindspore::ValueTuplePtr> &actual_seq_qlen,
       const std::optional<mindspore::ValueTuplePtr> &actual_seq_kvlen, const mindspore::Int64ImmPtr &head_num,
       const mindspore::FP32ImmPtr &keep_prob, const mindspore::FP32ImmPtr &scale_value,
       const mindspore::Int64ImmPtr &pre_tokens, const mindspore::Int64ImmPtr &next_tokens,
       const mindspore::Int64ImmPtr &inner_precise, const mindspore::Int64ImmPtr &input_layout,
       const mindspore::Int64ImmPtr &sparse_mode) override;

  tensor::BaseTensorPtr FlashAttentionScoreGradAscend::Customize(
    const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &query, const BaseTensorPtr &key,
    const BaseTensorPtr &value, const BaseTensorPtr &dy, const std::optional<BaseTensorPtr> &pse_shift,
    const std::optional<BaseTensorPtr> &drop_mask, const std::optional<BaseTensorPtr> &padding_mask,
    const std::optional<BaseTensorPtr> &attn_mask, const std::optional<BaseTensorPtr> &softmax_max,
    const std::optional<BaseTensorPtr> &softmax_sum, const std::optional<BaseTensorPtr> &softmax_in,
    const std::optional<BaseTensorPtr> &attention_in, const std::optional<ValueTuplePtr> &prefix,
    const std::optional<ValueTuplePtr> &actual_seq_qlen, const std::optional<ValueTuplePtr> &actual_seq_kvlen,
    const Int64ImmPtr head_num, const FP32ImmPtr keep_prob, const FP32ImmPtr scale_value, const Int64ImmPtr pre_tokens,
    const Int64ImmPtr next_tokens, const Int64ImmPtr inner_precise, const Int64ImmPtr input_layout,
    const Int64ImmPtr sparse_mode);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CALL_FLASH_ATTENTION_SCORE_GRAD_H_
