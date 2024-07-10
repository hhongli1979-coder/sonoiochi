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

#include "plugin/device/cpu/kernel/pyboost/auto_generate/moe_finalize_routing.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/cpu/kernel/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr MoeFinalizeRoutingCPU::Call(const BaseTensorPtr &expanded_x_tensor, const BaseTensorPtr &x1_tensor, const std::optional<BaseTensorPtr> &x2_tensor, const std::optional<BaseTensorPtr> &bias_tensor, const std::optional<BaseTensorPtr> &scales_tensor, const std::optional<BaseTensorPtr> &expanded_row_idx_tensor, const std::optional<BaseTensorPtr> &expanded_expert_idx_tensor) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(expanded_x_tensor, x1_tensor, x2_tensor, bias_tensor, scales_tensor, expanded_row_idx_tensor, expanded_expert_idx_tensor);
  
  
  MS_EXCEPTION_IF_NULL(primitive());
  std::pair<bool, KernelAttr> kernel_attr_pair;
  if (output_value_simple_info_ == nullptr) {
    kernel_attr_pair = PyBoostUtils::SelectKernel(input_abs_, output_abs_, device_context_, primitive_->name());
  } else {
    AbstractConverter *abs_converter = &kAbstractConverter;
    kernel_attr_pair = PyBoostUtils::SelectKernel(abs_converter, device_context_, primitive_->name(), output_value_simple_info_, expanded_x_tensor, x1_tensor, x2_tensor, bias_tensor, scales_tensor, expanded_row_idx_tensor, expanded_expert_idx_tensor);
  }
  if (kernel_attr_pair.first || op_name() == "Cast") {
    // Create device address for input tensors
    auto op = get_op();
    PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), expanded_x_tensor, x1_tensor, x2_tensor, bias_tensor, scales_tensor, expanded_row_idx_tensor, expanded_expert_idx_tensor);
  
    // Create device address for output tensors
    PyBoostUtils::PrepareOpOutputs(device_context_, 0, outputs_);
    
    ProfileMemoryInfo();
  
    // Async
    PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([this, op, expanded_x_tensor, x1_tensor, x2_tensor, bias_tensor, scales_tensor, expanded_row_idx_tensor, expanded_expert_idx_tensor]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
  
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, expanded_x_tensor, x1_tensor, x2_tensor, bias_tensor, scales_tensor, expanded_row_idx_tensor, expanded_expert_idx_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      // Get inputs kernel tensors, the not-tensor value will malloc here
      const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), expanded_x_tensor, x1_tensor, x2_tensor, bias_tensor, scales_tensor, expanded_row_idx_tensor, expanded_expert_idx_tensor);
  
      // Get outputs kernel tensors
      const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);
  
      // Launch kernel
      PyBoostUtils::LaunchKernel(primitive(), op->device_context(), input_address_info, output_address_info);
    }));
    MS_LOG(DEBUG) << op_name() << " call end";
    return outputs_[0];
  } else {
    auto &select_kernel = kernel_attr_pair.second;
    const auto &real_expanded_x_tensor = PyBoostUtils::CastTensor(expanded_x_tensor, select_kernel.input_type()[0].dtype, "CPU");
    const auto &real_x1_tensor = PyBoostUtils::CastTensor(x1_tensor, select_kernel.input_type()[1].dtype, "CPU");
    const auto &real_x2_tensor = PyBoostUtils::CastTensor(x2_tensor, select_kernel.input_type()[2].dtype, "CPU");
    const auto &real_bias_tensor = PyBoostUtils::CastTensor(bias_tensor, select_kernel.input_type()[3].dtype, "CPU");
    const auto &real_scales_tensor = PyBoostUtils::CastTensor(scales_tensor, select_kernel.input_type()[4].dtype, "CPU");
    const auto &real_expanded_row_idx_tensor = PyBoostUtils::CastTensor(expanded_row_idx_tensor, select_kernel.input_type()[5].dtype, "CPU");
    const auto &real_expanded_expert_idx_tensor = PyBoostUtils::CastTensor(expanded_expert_idx_tensor, select_kernel.input_type()[6].dtype, "CPU");
    const auto &op = CREATE_PYBOOST_OP(MoeFinalizeRouting, "CPU");
    (void)op->Call(real_expanded_x_tensor, real_x1_tensor, real_x2_tensor, real_bias_tensor, real_scales_tensor, real_expanded_row_idx_tensor, real_expanded_expert_idx_tensor);
    std::vector<TypeId> output_types;
    for (auto &tensor : outputs()) {
      (void)output_types.emplace_back(tensor->data_type());
    }
    const auto &real_output = PyBoostUtils::CastTensor(op->outputs(), output_types, "CPU");
    set_outputs(real_output);
    return outputs_[0];
  }
}
MS_REG_PYBOOST_OP(CPU, MoeFinalizeRouting);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
