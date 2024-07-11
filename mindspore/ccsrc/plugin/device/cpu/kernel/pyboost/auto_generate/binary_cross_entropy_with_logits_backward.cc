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

#include "plugin/device/cpu/kernel/pyboost/auto_generate/binary_cross_entropy_with_logits_backward.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/cpu/kernel/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr BinaryCrossEntropyWithLogitsBackwardCPU::Call(const BaseTensorPtr &grad_output_tensor, const BaseTensorPtr &input_tensor, const BaseTensorPtr &target_tensor, const std::optional<BaseTensorPtr> &weight_tensor, const std::optional<BaseTensorPtr> &posWeight_tensor, const Int64ImmPtr &reduction) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(grad_output_tensor, input_tensor, target_tensor, weight_tensor, posWeight_tensor, reduction);
  
  
  MS_EXCEPTION_IF_NULL(primitive());
  std::pair<bool, KernelAttr> kernel_attr_pair;
  if (output_value_simple_info_ == nullptr) {
    kernel_attr_pair = PyBoostUtils::SelectKernel(input_abs_, output_abs_, device_context_, primitive_->name());
  } else {
    AbstractConverter *abs_converter = &kAbstractConverter;
    kernel_attr_pair = PyBoostUtils::SelectKernel(abs_converter, device_context_, primitive_->name(), output_value_simple_info_, grad_output_tensor, input_tensor, target_tensor, weight_tensor, posWeight_tensor, reduction);
  }
  if (kernel_attr_pair.first || op_name() == "Cast") {
    // Create device address for input tensors
    auto op = get_op();
    PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), grad_output_tensor, input_tensor, target_tensor, weight_tensor, posWeight_tensor);
  
    // Create device address for output tensors
    PyBoostUtils::PrepareOpOutputs(device_context_, 0, outputs_);
    
    ProfileMemoryInfo();
  
    // Async
    PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([this, op, grad_output_tensor, input_tensor, target_tensor, weight_tensor, posWeight_tensor, reduction]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
  
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, grad_output_tensor, input_tensor, target_tensor, weight_tensor, posWeight_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      // Get inputs kernel tensors, the not-tensor value will malloc here
      const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), grad_output_tensor, input_tensor, target_tensor, weight_tensor, posWeight_tensor, reduction);
  
      // Get outputs kernel tensors
      const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);
  
      // Launch kernel
      PyBoostUtils::LaunchKernel(primitive(), op->device_context(), input_address_info, output_address_info);
    }));
    MS_LOG(DEBUG) << op_name() << " call end";
    return outputs_[0];
  } else {
    auto &select_kernel = kernel_attr_pair.second;
    const auto &real_grad_output_tensor = PyBoostUtils::CastTensor(grad_output_tensor, select_kernel.input_type()[0].dtype, "CPU");
    const auto &real_input_tensor = PyBoostUtils::CastTensor(input_tensor, select_kernel.input_type()[1].dtype, "CPU");
    const auto &real_target_tensor = PyBoostUtils::CastTensor(target_tensor, select_kernel.input_type()[2].dtype, "CPU");
    const auto &real_weight_tensor = PyBoostUtils::CastTensor(weight_tensor, select_kernel.input_type()[3].dtype, "CPU");
    const auto &real_posWeight_tensor = PyBoostUtils::CastTensor(posWeight_tensor, select_kernel.input_type()[4].dtype, "CPU");
    const auto &op = CREATE_PYBOOST_OP(BinaryCrossEntropyWithLogitsBackward, "CPU");
    (void)op->Call(real_grad_output_tensor, real_input_tensor, real_target_tensor, real_weight_tensor, real_posWeight_tensor, reduction);
    std::vector<TypeId> output_types;
    for (auto &tensor : outputs()) {
      (void)output_types.emplace_back(tensor->data_type());
    }
    const auto &real_output = PyBoostUtils::CastTensor(op->outputs(), output_types, "CPU");
    set_outputs(real_output);
    return outputs_[0];
  }
}
MS_REG_PYBOOST_OP(CPU, BinaryCrossEntropyWithLogitsBackward);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
