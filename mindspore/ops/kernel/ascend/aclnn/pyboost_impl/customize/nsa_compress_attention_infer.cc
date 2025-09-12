/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "/kernel/ascend/aclnn/pyboost_impl/customize/nsa_compress_attention_infer.h"
#include <memory>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "pyboost/op_register.h"
#include "pyboost/pyboost_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr NsaCompressAttentionInferAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const TensorPtr &query, const TensorPtr &key, const TensorPtr &value,
  const std::optional<TensorPtr> &attention_mask_optional, const std::optional<TensorPtr> &block_table_optional,
  const std::optional<TensorPtr> &actual_q_seq_len_optional,
  const std::optional<TensorPtr> &actual_cmp_kv_seq_len_optional,
  const std::optional<TensorPtr> &actual_sel_kv_seq_len_optional, const std::optional<TensorPtr> &top_k_mask_optional,
  const Int64ImmPtr &num_heads, const Int64ImmPtr &num_key_value_heads, const Int64ImmPtr &select_block_size,
  const Int64ImmPtr &select_block_count, const Int64ImmPtr &compress_block_size,
  const Int64ImmPtr &compress_block_stride, const FP32ImmPtr &scale_value, const Int64ImmPtr &layout_optional,
  const Int64ImmPtr &page_block_size, const Int64ImmPtr &sparse_mode) {
  MS_LOG(DEBUG) << "Call NsaCompressAttentionInfer start";
  auto num_heads_int = GetValue<int64_t>(num_heads);
  auto num_key_value_heads_int = GetValue<int64_t>(num_key_value_heads);
  auto select_block_size_int = GetValue<int64_t>(select_block_size);
  auto select_block_count_int = GetValue<int64_t>(select_block_count);
  auto compress_block_size_int = GetValue<int64_t>(compress_block_size);
  auto compress_block_stride_int = GetValue<int64_t>(compress_block_stride);
  auto scale_value_float = GetValue<float>(scale_value);
  auto scale_value_double = static_cast<double>(scale_value_float);
  auto layout_str = device::ascend::FASInputLayoutMode::ConvertEnumToString(GetValue<int64_t>(layout_optional));
  auto page_block_size_int = GetValue<int64_t>(page_block_size);
  auto sparse_mode_int = GetValue<int64_t>(sparse_mode);
  OpRunner::InferOpOutput(op, query, key, value, attention_mask_optional, block_table_optional,
                          actual_q_seq_len_optional, actual_cmp_kv_seq_len_optional, actual_sel_kv_seq_len_optional,
                          top_k_mask_optional, num_heads, num_key_value_heads, select_block_size, select_block_count,
                          compress_block_size, compress_block_stride, scale_value, layout_optional, page_block_size,
                          sparse_mode);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), query, key, value, attention_mask_optional,
                                block_table_optional, actual_q_seq_len_optional, actual_cmp_kv_seq_len_optional,
                                actual_sel_kv_seq_len_optional, top_k_mask_optional);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, query, key, value, attention_mask_optional, block_table_optional, actual_q_seq_len_optional,
     actual_cmp_kv_seq_len_optional, actual_sel_kv_seq_len_optional, top_k_mask_optional, num_heads_int,
     num_key_value_heads_int, select_block_size_int, select_block_count_int, compress_block_size_int,
     compress_block_stride_int, scale_value_double, layout_str, page_block_size_int, sparse_mode_int]() {
      MS_LOG(DEBUG) << "Run device task NsaCompressAttentionInfer start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, query, key, value, attention_mask_optional, block_table_optional,
                                   actual_q_seq_len_optional, actual_cmp_kv_seq_len_optional,
                                   actual_sel_kv_seq_len_optional, top_k_mask_optional);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      LAUNCH_ACLNN(aclnnNsaCompressAttentionInfer, device_context, op->stream_id(), query, key, value,
                   attention_mask_optional, block_table_optional, actual_q_seq_len_optional,
                   actual_cmp_kv_seq_len_optional, actual_sel_kv_seq_len_optional, top_k_mask_optional, num_heads_int,
                   num_key_value_heads_int, select_block_size_int, select_block_count_int, compress_block_size_int,
                   compress_block_stride_int, scale_value_double, layout_str, page_block_size_int, sparse_mode_int,
                   outputs[0], outputs[1]);
      MS_LOG(DEBUG) << "Run device task NsaCompressAttentionInfer end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
