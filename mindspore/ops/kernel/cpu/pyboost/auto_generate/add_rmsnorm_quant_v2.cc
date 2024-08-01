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

#include "kernel/cpu/pyboost/auto_generate/add_rmsnorm_quant_v2.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/cpu/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "op_def/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> AddRmsNormQuantV2CPU::Call(const BaseTensorPtr &x1_tensor, const BaseTensorPtr &x2_tensor, const BaseTensorPtr &gamma_tensor, const BaseTensorPtr &scale_tensor, const BaseTensorPtr &offset_tensor, const FP32ImmPtr &epsilon) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(x1_tensor, x2_tensor, gamma_tensor, scale_tensor, offset_tensor, epsilon);
  
  
  MS_EXCEPTION_IF_NULL(primitive());
  std::pair<bool, KernelAttr> kernel_attr_pair;
  if (output_value_simple_info_ == nullptr) {
    kernel_attr_pair = PyBoostUtils::SelectKernel(input_abs_, output_abs_, device_context_, primitive_->name());
  } else {
    AbstractConverter *abs_converter = &kAbstractConverter;
    kernel_attr_pair = PyBoostUtils::SelectKernel(abs_converter, device_context_, primitive_->name(), output_value_simple_info_, x1_tensor, x2_tensor, gamma_tensor, scale_tensor, offset_tensor, epsilon);
  }
  if (kernel_attr_pair.first || op_name() == "Cast") {
    // Create device address for input tensors
    auto op = get_op();
    PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), x1_tensor, x2_tensor, gamma_tensor, scale_tensor, offset_tensor);
  
    // Create device address for output tensors
    PyBoostUtils::PrepareOpOutputs(device_context_, 0, outputs_);
    
    ProfileMemoryInfo();
  
    // Async
    PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([this, op, x1_tensor, x2_tensor, gamma_tensor, scale_tensor, offset_tensor, epsilon]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
  
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, x1_tensor, x2_tensor, gamma_tensor, scale_tensor, offset_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      // Get inputs kernel tensors, the not-tensor value will malloc here
      const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), x1_tensor, x2_tensor, gamma_tensor, scale_tensor, offset_tensor, epsilon);
  
      // Get outputs kernel tensors
      const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);
  
      // Launch kernel
      PyBoostUtils::LaunchKernel(primitive(), op->device_context(), input_address_info, output_address_info);
    }));
    MS_LOG(DEBUG) << op_name() << " call end";
    return std::make_tuple(outputs_[0],outputs_[1],outputs_[2]);
  } else {
    auto &select_kernel = kernel_attr_pair.second;
    const auto &real_x1_tensor = PyBoostUtils::CastTensor(x1_tensor, select_kernel.input_type()[0].dtype, "CPU");
    const auto &real_x2_tensor = PyBoostUtils::CastTensor(x2_tensor, select_kernel.input_type()[1].dtype, "CPU");
    const auto &real_gamma_tensor = PyBoostUtils::CastTensor(gamma_tensor, select_kernel.input_type()[2].dtype, "CPU");
    const auto &real_scale_tensor = PyBoostUtils::CastTensor(scale_tensor, select_kernel.input_type()[3].dtype, "CPU");
    const auto &real_offset_tensor = PyBoostUtils::CastTensor(offset_tensor, select_kernel.input_type()[4].dtype, "CPU");
    const auto &op = CREATE_PYBOOST_OP(AddRmsNormQuantV2, "CPU");
    (void)op->Call(real_x1_tensor, real_x2_tensor, real_gamma_tensor, real_scale_tensor, real_offset_tensor, epsilon);
    std::vector<TypeId> output_types;
    for (auto &tensor : outputs()) {
      (void)output_types.emplace_back(tensor->data_type());
    }
    const auto &real_output = PyBoostUtils::CastTensor(op->outputs(), output_types, "CPU");
    set_outputs(real_output);
    return std::make_tuple(outputs_[0],outputs_[1],outputs_[2]);
  }
}
MS_REG_PYBOOST_OP(CPU, AddRmsNormQuantV2);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
