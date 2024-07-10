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

#include "plugin/device/cpu/kernel/pyboost/auto_generate/flash_attention_score_grad.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/cpu/kernel/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> FlashAttentionScoreGradCPU::Call(const BaseTensorPtr &query_tensor, const BaseTensorPtr &key_tensor, const BaseTensorPtr &value_tensor, const BaseTensorPtr &dy_tensor, const std::optional<BaseTensorPtr> &pse_shift_tensor, const std::optional<BaseTensorPtr> &drop_mask_tensor, const std::optional<BaseTensorPtr> &padding_mask_tensor, const std::optional<BaseTensorPtr> &atten_mask_tensor, const std::optional<BaseTensorPtr> &softmax_max_tensor, const std::optional<BaseTensorPtr> &softmax_sum_tensor, const std::optional<BaseTensorPtr> &softmax_in_tensor, const std::optional<BaseTensorPtr> &attention_in_tensor, const std::optional<ValueTuplePtr> &prefix, const std::optional<ValueTuplePtr> &actual_seq_qlen, const std::optional<ValueTuplePtr> &actual_seq_kvlen, const Int64ImmPtr &head_num, const FP32ImmPtr &keep_prob, const FP32ImmPtr &scale_value, const Int64ImmPtr &pre_tokens, const Int64ImmPtr &next_tokens, const Int64ImmPtr &inner_precise, const Int64ImmPtr &input_layout, const Int64ImmPtr &sparse_mode) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(query_tensor, key_tensor, value_tensor, dy_tensor, pse_shift_tensor, drop_mask_tensor, padding_mask_tensor, atten_mask_tensor, softmax_max_tensor, softmax_sum_tensor, softmax_in_tensor, attention_in_tensor, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);
  
  
  MS_EXCEPTION_IF_NULL(primitive());
  std::pair<bool, KernelAttr> kernel_attr_pair;
  if (output_value_simple_info_ == nullptr) {
    kernel_attr_pair = PyBoostUtils::SelectKernel(input_abs_, output_abs_, device_context_, primitive_->name());
  } else {
    AbstractConverter *abs_converter = &kAbstractConverter;
    kernel_attr_pair = PyBoostUtils::SelectKernel(abs_converter, device_context_, primitive_->name(), output_value_simple_info_, query_tensor, key_tensor, value_tensor, dy_tensor, pse_shift_tensor, drop_mask_tensor, padding_mask_tensor, atten_mask_tensor, softmax_max_tensor, softmax_sum_tensor, softmax_in_tensor, attention_in_tensor, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);
  }
  if (kernel_attr_pair.first || op_name() == "Cast") {
    // Create device address for input tensors
    auto op = get_op();
    PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), query_tensor, key_tensor, value_tensor, dy_tensor, pse_shift_tensor, drop_mask_tensor, padding_mask_tensor, atten_mask_tensor, softmax_max_tensor, softmax_sum_tensor, softmax_in_tensor, attention_in_tensor);
  
    // Create device address for output tensors
    PyBoostUtils::PrepareOpOutputs(device_context_, 0, outputs_);
    
    ProfileMemoryInfo();
  
    // Async
    PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([this, op, query_tensor, key_tensor, value_tensor, dy_tensor, pse_shift_tensor, drop_mask_tensor, padding_mask_tensor, atten_mask_tensor, softmax_max_tensor, softmax_sum_tensor, softmax_in_tensor, attention_in_tensor, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
  
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, query_tensor, key_tensor, value_tensor, dy_tensor, pse_shift_tensor, drop_mask_tensor, padding_mask_tensor, atten_mask_tensor, softmax_max_tensor, softmax_sum_tensor, softmax_in_tensor, attention_in_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      // Get inputs kernel tensors, the not-tensor value will malloc here
      const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), query_tensor, key_tensor, value_tensor, dy_tensor, pse_shift_tensor, drop_mask_tensor, padding_mask_tensor, atten_mask_tensor, softmax_max_tensor, softmax_sum_tensor, softmax_in_tensor, attention_in_tensor, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);
  
      // Get outputs kernel tensors
      const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);
  
      // Launch kernel
      PyBoostUtils::LaunchKernel(primitive(), op->device_context(), input_address_info, output_address_info);
    }));
    MS_LOG(DEBUG) << op_name() << " call end";
    return std::make_tuple(outputs_[0],outputs_[1],outputs_[2],outputs_[3]);
  } else {
    auto &select_kernel = kernel_attr_pair.second;
    const auto &real_query_tensor = PyBoostUtils::CastTensor(query_tensor, select_kernel.input_type()[0].dtype, "CPU");
    const auto &real_key_tensor = PyBoostUtils::CastTensor(key_tensor, select_kernel.input_type()[1].dtype, "CPU");
    const auto &real_value_tensor = PyBoostUtils::CastTensor(value_tensor, select_kernel.input_type()[2].dtype, "CPU");
    const auto &real_dy_tensor = PyBoostUtils::CastTensor(dy_tensor, select_kernel.input_type()[3].dtype, "CPU");
    const auto &real_pse_shift_tensor = PyBoostUtils::CastTensor(pse_shift_tensor, select_kernel.input_type()[4].dtype, "CPU");
    const auto &real_drop_mask_tensor = PyBoostUtils::CastTensor(drop_mask_tensor, select_kernel.input_type()[5].dtype, "CPU");
    const auto &real_padding_mask_tensor = PyBoostUtils::CastTensor(padding_mask_tensor, select_kernel.input_type()[6].dtype, "CPU");
    const auto &real_atten_mask_tensor = PyBoostUtils::CastTensor(atten_mask_tensor, select_kernel.input_type()[7].dtype, "CPU");
    const auto &real_softmax_max_tensor = PyBoostUtils::CastTensor(softmax_max_tensor, select_kernel.input_type()[8].dtype, "CPU");
    const auto &real_softmax_sum_tensor = PyBoostUtils::CastTensor(softmax_sum_tensor, select_kernel.input_type()[9].dtype, "CPU");
    const auto &real_softmax_in_tensor = PyBoostUtils::CastTensor(softmax_in_tensor, select_kernel.input_type()[10].dtype, "CPU");
    const auto &real_attention_in_tensor = PyBoostUtils::CastTensor(attention_in_tensor, select_kernel.input_type()[11].dtype, "CPU");
    const auto &op = CREATE_PYBOOST_OP(FlashAttentionScoreGrad, "CPU");
    (void)op->Call(real_query_tensor, real_key_tensor, real_value_tensor, real_dy_tensor, real_pse_shift_tensor, real_drop_mask_tensor, real_padding_mask_tensor, real_atten_mask_tensor, real_softmax_max_tensor, real_softmax_sum_tensor, real_softmax_in_tensor, real_attention_in_tensor, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);
    std::vector<TypeId> output_types;
    for (auto &tensor : outputs()) {
      (void)output_types.emplace_back(tensor->data_type());
    }
    const auto &real_output = PyBoostUtils::CastTensor(op->outputs(), output_types, "CPU");
    set_outputs(real_output);
    return std::make_tuple(outputs_[0],outputs_[1],outputs_[2],outputs_[3]);
  }
}
MS_REG_PYBOOST_OP(CPU, FlashAttentionScoreGrad);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
