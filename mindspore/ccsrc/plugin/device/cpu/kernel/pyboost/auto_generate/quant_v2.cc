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

#include "plugin/device/cpu/kernel/pyboost/auto_generate/quant_v2.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/cpu/kernel/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr QuantV2CPU::Call(const BaseTensorPtr &x_tensor, const BaseTensorPtr &scale_tensor, const BaseTensorPtr &offset_tensor, const BoolImmPtr &sqrt_mode, const Int64ImmPtr &rounding_mode, const Int64ImmPtr &dst_type) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(x_tensor, scale_tensor, offset_tensor, sqrt_mode, rounding_mode, dst_type);
  
  
  MS_EXCEPTION_IF_NULL(primitive());
  std::pair<bool, KernelAttr> kernel_attr_pair;
  if (output_value_simple_info_ == nullptr) {
    kernel_attr_pair = PyBoostUtils::SelectKernel(input_abs_, output_abs_, device_context_, primitive_->name());
  } else {
    AbstractConverter *abs_converter = &kAbstractConverter;
    kernel_attr_pair = PyBoostUtils::SelectKernel(abs_converter, device_context_, primitive_->name(), output_value_simple_info_, x_tensor, scale_tensor, offset_tensor, sqrt_mode, rounding_mode, dst_type);
  }
  if (kernel_attr_pair.first || op_name() == "Cast") {
    // Create device address for input tensors
    auto op = get_op();
    PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), x_tensor, scale_tensor, offset_tensor);
  
    // Create device address for output tensors
    PyBoostUtils::PrepareOpOutputs(device_context_, 0, outputs_);
    
    ProfileMemoryInfo();
  
    // Async
    PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([this, op, x_tensor, scale_tensor, offset_tensor, sqrt_mode, rounding_mode, dst_type]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
  
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, x_tensor, scale_tensor, offset_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      // Get inputs kernel tensors, the not-tensor value will malloc here
      const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), x_tensor, scale_tensor, offset_tensor, sqrt_mode, rounding_mode, dst_type);
  
      // Get outputs kernel tensors
      const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);
  
      // Launch kernel
      PyBoostUtils::LaunchKernel(primitive(), op->device_context(), input_address_info, output_address_info);
    }));
    MS_LOG(DEBUG) << op_name() << " call end";
    return outputs_[0];
  } else {
    auto &select_kernel = kernel_attr_pair.second;
    const auto &real_x_tensor = PyBoostUtils::CastTensor(x_tensor, select_kernel.input_type()[0].dtype, "CPU");
    const auto &real_scale_tensor = PyBoostUtils::CastTensor(scale_tensor, select_kernel.input_type()[1].dtype, "CPU");
    const auto &real_offset_tensor = PyBoostUtils::CastTensor(offset_tensor, select_kernel.input_type()[2].dtype, "CPU");
    const auto &op = CREATE_PYBOOST_OP(QuantV2, "CPU");
    (void)op->Call(real_x_tensor, real_scale_tensor, real_offset_tensor, sqrt_mode, rounding_mode, dst_type);
    std::vector<TypeId> output_types;
    for (auto &tensor : outputs()) {
      (void)output_types.emplace_back(tensor->data_type());
    }
    const auto &real_output = PyBoostUtils::CastTensor(op->outputs(), output_types, "CPU");
    set_outputs(real_output);
    return outputs_[0];
  }
}
MS_REG_PYBOOST_OP(CPU, QuantV2);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
