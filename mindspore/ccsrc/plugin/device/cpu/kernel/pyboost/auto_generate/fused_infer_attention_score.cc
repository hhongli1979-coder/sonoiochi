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

#include "plugin/device/cpu/kernel/pyboost/auto_generate/fused_infer_attention_score.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/cpu/kernel/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr> FusedInferAttentionScoreCPU::Call(const BaseTensorPtr &query_tensor, const ValueTuplePtr &key_tensor_list, const ValueTuplePtr &value_tensor_list, const std::optional<BaseTensorPtr> &pse_shift_tensor, const std::optional<BaseTensorPtr> &attn_mask_tensor, const std::optional<BaseTensorPtr> &actual_seq_lengths_tensor, const std::optional<BaseTensorPtr> &actual_seq_lengths_kv_tensor, const std::optional<BaseTensorPtr> &dequant_scale1_tensor, const std::optional<BaseTensorPtr> &quant_scale1_tensor, const std::optional<BaseTensorPtr> &dequant_scale2_tensor, const std::optional<BaseTensorPtr> &quant_scale2_tensor, const std::optional<BaseTensorPtr> &quant_offset2_tensor, const std::optional<BaseTensorPtr> &antiquant_scale_tensor, const std::optional<BaseTensorPtr> &antiquant_offset_tensor, const std::optional<BaseTensorPtr> &block_table_tensor, const std::optional<BaseTensorPtr> &query_padding_size_tensor, const std::optional<BaseTensorPtr> &kv_padding_size_tensor, const Int64ImmPtr &num_heads, const FP32ImmPtr &scale_value, const Int64ImmPtr &pre_tokens, const Int64ImmPtr &next_tokens, const Int64ImmPtr &input_layout, const Int64ImmPtr &num_key_value_heads, const Int64ImmPtr &sparse_mode, const Int64ImmPtr &inner_precise, const Int64ImmPtr &block_size, const Int64ImmPtr &antiquant_mode, const BoolImmPtr &softmax_lse_flag) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(query_tensor, key_tensor_list, value_tensor_list, pse_shift_tensor, attn_mask_tensor, actual_seq_lengths_tensor, actual_seq_lengths_kv_tensor, dequant_scale1_tensor, quant_scale1_tensor, dequant_scale2_tensor, quant_scale2_tensor, quant_offset2_tensor, antiquant_scale_tensor, antiquant_offset_tensor, block_table_tensor, query_padding_size_tensor, kv_padding_size_tensor, num_heads, scale_value, pre_tokens, next_tokens, input_layout, num_key_value_heads, sparse_mode, inner_precise, block_size, antiquant_mode, softmax_lse_flag);
  
  std::vector<BaseTensorPtr> key_tensor_list_vector = ConvertValueTupleToVector<BaseTensorPtr>(key_tensor_list);
  std::vector<BaseTensorPtr> value_tensor_list_vector = ConvertValueTupleToVector<BaseTensorPtr>(value_tensor_list);
  MS_EXCEPTION_IF_NULL(primitive());
  std::pair<bool, KernelAttr> kernel_attr_pair;
  if (output_value_simple_info_ == nullptr) {
    kernel_attr_pair = PyBoostUtils::SelectKernel(input_abs_, output_abs_, device_context_, primitive_->name());
  } else {
    AbstractConverter *abs_converter = &kAbstractConverter;
    kernel_attr_pair = PyBoostUtils::SelectKernel(abs_converter, device_context_, primitive_->name(), output_value_simple_info_, query_tensor, key_tensor_list, value_tensor_list, pse_shift_tensor, attn_mask_tensor, actual_seq_lengths_tensor, actual_seq_lengths_kv_tensor, dequant_scale1_tensor, quant_scale1_tensor, dequant_scale2_tensor, quant_scale2_tensor, quant_offset2_tensor, antiquant_scale_tensor, antiquant_offset_tensor, block_table_tensor, query_padding_size_tensor, kv_padding_size_tensor, num_heads, scale_value, pre_tokens, next_tokens, input_layout, num_key_value_heads, sparse_mode, inner_precise, block_size, antiquant_mode, softmax_lse_flag);
  }
  if (kernel_attr_pair.first || op_name() == "Cast") {
    // Create device address for input tensors
    auto op = get_op();
    PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), query_tensor, key_tensor_list_vector, value_tensor_list_vector, pse_shift_tensor, attn_mask_tensor, actual_seq_lengths_tensor, actual_seq_lengths_kv_tensor, dequant_scale1_tensor, quant_scale1_tensor, dequant_scale2_tensor, quant_scale2_tensor, quant_offset2_tensor, antiquant_scale_tensor, antiquant_offset_tensor, block_table_tensor, query_padding_size_tensor, kv_padding_size_tensor);
  
    // Create device address for output tensors
    PyBoostUtils::PrepareOpOutputs(device_context_, 0, outputs_);
    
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
      PyBoostUtils::LaunchKernel(primitive(), op->device_context(), input_address_info, output_address_info);
    }));
    MS_LOG(DEBUG) << op_name() << " call end";
    return std::make_tuple(outputs_[0],outputs_[1]);
  } else {
    auto &select_kernel = kernel_attr_pair.second;
    const auto &real_query_tensor = PyBoostUtils::CastTensor(query_tensor, select_kernel.input_type()[0].dtype, "CPU");
    const auto &real_key_tensor_list_vector = PyBoostUtils::CastTensor(key_tensor_list_vector, select_kernel.input_type()[1].dtype, "CPU");
    const auto &real_value_tensor_list_vector = PyBoostUtils::CastTensor(value_tensor_list_vector, select_kernel.input_type()[2].dtype, "CPU");
    const auto &real_pse_shift_tensor = PyBoostUtils::CastTensor(pse_shift_tensor, select_kernel.input_type()[3].dtype, "CPU");
    const auto &real_attn_mask_tensor = PyBoostUtils::CastTensor(attn_mask_tensor, select_kernel.input_type()[4].dtype, "CPU");
    const auto &real_actual_seq_lengths_tensor = PyBoostUtils::CastTensor(actual_seq_lengths_tensor, select_kernel.input_type()[5].dtype, "CPU");
    const auto &real_actual_seq_lengths_kv_tensor = PyBoostUtils::CastTensor(actual_seq_lengths_kv_tensor, select_kernel.input_type()[6].dtype, "CPU");
    const auto &real_dequant_scale1_tensor = PyBoostUtils::CastTensor(dequant_scale1_tensor, select_kernel.input_type()[7].dtype, "CPU");
    const auto &real_quant_scale1_tensor = PyBoostUtils::CastTensor(quant_scale1_tensor, select_kernel.input_type()[8].dtype, "CPU");
    const auto &real_dequant_scale2_tensor = PyBoostUtils::CastTensor(dequant_scale2_tensor, select_kernel.input_type()[9].dtype, "CPU");
    const auto &real_quant_scale2_tensor = PyBoostUtils::CastTensor(quant_scale2_tensor, select_kernel.input_type()[10].dtype, "CPU");
    const auto &real_quant_offset2_tensor = PyBoostUtils::CastTensor(quant_offset2_tensor, select_kernel.input_type()[11].dtype, "CPU");
    const auto &real_antiquant_scale_tensor = PyBoostUtils::CastTensor(antiquant_scale_tensor, select_kernel.input_type()[12].dtype, "CPU");
    const auto &real_antiquant_offset_tensor = PyBoostUtils::CastTensor(antiquant_offset_tensor, select_kernel.input_type()[13].dtype, "CPU");
    const auto &real_block_table_tensor = PyBoostUtils::CastTensor(block_table_tensor, select_kernel.input_type()[14].dtype, "CPU");
    const auto &real_query_padding_size_tensor = PyBoostUtils::CastTensor(query_padding_size_tensor, select_kernel.input_type()[15].dtype, "CPU");
    const auto &real_kv_padding_size_tensor = PyBoostUtils::CastTensor(kv_padding_size_tensor, select_kernel.input_type()[16].dtype, "CPU");
    const auto &op = CREATE_PYBOOST_OP(FusedInferAttentionScore, "CPU");
    (void)op->Call(real_query_tensor, PyBoostUtils::ConvertTensorVectorToTuple(real_key_tensor_list_vector), PyBoostUtils::ConvertTensorVectorToTuple(real_value_tensor_list_vector), real_pse_shift_tensor, real_attn_mask_tensor, real_actual_seq_lengths_tensor, real_actual_seq_lengths_kv_tensor, real_dequant_scale1_tensor, real_quant_scale1_tensor, real_dequant_scale2_tensor, real_quant_scale2_tensor, real_quant_offset2_tensor, real_antiquant_scale_tensor, real_antiquant_offset_tensor, real_block_table_tensor, real_query_padding_size_tensor, real_kv_padding_size_tensor, num_heads, scale_value, pre_tokens, next_tokens, input_layout, num_key_value_heads, sparse_mode, inner_precise, block_size, antiquant_mode, softmax_lse_flag);
    std::vector<TypeId> output_types;
    for (auto &tensor : outputs()) {
      (void)output_types.emplace_back(tensor->data_type());
    }
    const auto &real_output = PyBoostUtils::CastTensor(op->outputs(), output_types, "CPU");
    set_outputs(real_output);
    return std::make_tuple(outputs_[0],outputs_[1]);
  }
}
MS_REG_PYBOOST_OP(CPU, FusedInferAttentionScore);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
