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

#include "plugin/device/gpu/kernel/pyboost/auto_generate/fused_infer_attention_score.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "plugin/device/gpu/kernel/pyboost/pyboost_gpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr> FusedInferAttentionScoreGPU::Call(const BaseTensorPtr &query_tensor, const ValueTuplePtr &key_tensor_list, const ValueTuplePtr &value_tensor_list, const std::optional<BaseTensorPtr> &pse_shift_tensor, const std::optional<BaseTensorPtr> &attn_mask_tensor, const std::optional<BaseTensorPtr> &actual_seq_lengths_tensor, const std::optional<BaseTensorPtr> &actual_seq_lengths_kv_tensor, const std::optional<BaseTensorPtr> &dequant_scale1_tensor, const std::optional<BaseTensorPtr> &quant_scale1_tensor, const std::optional<BaseTensorPtr> &dequant_scale2_tensor, const std::optional<BaseTensorPtr> &quant_scale2_tensor, const std::optional<BaseTensorPtr> &quant_offset2_tensor, const std::optional<BaseTensorPtr> &antiquant_scale_tensor, const std::optional<BaseTensorPtr> &antiquant_offset_tensor, const std::optional<BaseTensorPtr> &block_table_tensor, const std::optional<BaseTensorPtr> &query_padding_size_tensor, const std::optional<BaseTensorPtr> &kv_padding_size_tensor, const Int64ImmPtr &num_heads, const FP32ImmPtr &scale_value, const Int64ImmPtr &pre_tokens, const Int64ImmPtr &next_tokens, const Int64ImmPtr &input_layout, const Int64ImmPtr &num_key_value_heads, const Int64ImmPtr &sparse_mode, const Int64ImmPtr &inner_precise, const Int64ImmPtr &block_size, const Int64ImmPtr &antiquant_mode, const BoolImmPtr &softmax_lse_flag) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(query_tensor, key_tensor_list, value_tensor_list, pse_shift_tensor, attn_mask_tensor, actual_seq_lengths_tensor, actual_seq_lengths_kv_tensor, dequant_scale1_tensor, quant_scale1_tensor, dequant_scale2_tensor, quant_scale2_tensor, quant_offset2_tensor, antiquant_scale_tensor, antiquant_offset_tensor, block_table_tensor, query_padding_size_tensor, kv_padding_size_tensor, num_heads, scale_value, pre_tokens, next_tokens, input_layout, num_key_value_heads, sparse_mode, inner_precise, block_size, antiquant_mode, softmax_lse_flag);
  
  std::vector<BaseTensorPtr> key_tensor_list_vector = ConvertValueTupleToVector<BaseTensorPtr>(key_tensor_list);
  std::vector<BaseTensorPtr> value_tensor_list_vector = ConvertValueTupleToVector<BaseTensorPtr>(value_tensor_list);
  
  auto op = get_op();
  // Create device address for input tensors
  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), query_tensor, key_tensor_list_vector, value_tensor_list_vector, pse_shift_tensor, attn_mask_tensor, actual_seq_lengths_tensor, actual_seq_lengths_kv_tensor, dequant_scale1_tensor, quant_scale1_tensor, dequant_scale2_tensor, quant_scale2_tensor, quant_offset2_tensor, antiquant_scale_tensor, antiquant_offset_tensor, block_table_tensor, query_padding_size_tensor, kv_padding_size_tensor);
  
  // Create device address for output tensors
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
  ProfileMemoryInfo();
  // Async
  PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>([this, op, query_tensor, key_tensor_list_vector, value_tensor_list_vector, pse_shift_tensor, attn_mask_tensor, actual_seq_lengths_tensor, actual_seq_lengths_kv_tensor, dequant_scale1_tensor, quant_scale1_tensor, dequant_scale2_tensor, quant_scale2_tensor, quant_offset2_tensor, antiquant_scale_tensor, antiquant_offset_tensor, block_table_tensor, query_padding_size_tensor, kv_padding_size_tensor, num_heads, scale_value, pre_tokens, next_tokens, input_layout, num_key_value_heads, sparse_mode, inner_precise, block_size, antiquant_mode, softmax_lse_flag]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
  
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, query_tensor, key_tensor_list_vector, value_tensor_list_vector, pse_shift_tensor, attn_mask_tensor, actual_seq_lengths_tensor, actual_seq_lengths_kv_tensor, dequant_scale1_tensor, quant_scale1_tensor, dequant_scale2_tensor, quant_scale2_tensor, quant_offset2_tensor, antiquant_scale_tensor, antiquant_offset_tensor, block_table_tensor, query_padding_size_tensor, kv_padding_size_tensor);
  
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
    // Get inputs kernel tensors, the not-tensor value will malloc here
    const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), query_tensor, key_tensor_list_vector, value_tensor_list_vector, pse_shift_tensor, attn_mask_tensor, actual_seq_lengths_tensor, actual_seq_lengths_kv_tensor, dequant_scale1_tensor, quant_scale1_tensor, dequant_scale2_tensor, quant_scale2_tensor, quant_offset2_tensor, antiquant_scale_tensor, antiquant_offset_tensor, block_table_tensor, query_padding_size_tensor, kv_padding_size_tensor, num_heads, scale_value, pre_tokens, next_tokens, input_layout, num_key_value_heads, sparse_mode, inner_precise, block_size, antiquant_mode, softmax_lse_flag);
  
    // Get outputs kernel tensors
    const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);
  
    // Launch kernel
    PyBoostUtils::LaunchKernel(primitive(), op->device_context(), input_address_info, output_address_info, op->stream_id());
  
    // Data sync
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
  }
  )
  );
  MS_LOG(DEBUG) << op_name() << " call end";
  return std::make_tuple(outputs_[0],outputs_[1]);
}
MS_REG_PYBOOST_OP(GPU, FusedInferAttentionScore);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
