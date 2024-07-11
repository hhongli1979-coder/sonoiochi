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

#include "plugin/device/cpu/kernel/pyboost/auto_generate/group_norm_grad.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/cpu/kernel/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> GroupNormGradCPU::Call(const BaseTensorPtr &dy_tensor, const BaseTensorPtr &x_tensor, const BaseTensorPtr &mean_tensor, const BaseTensorPtr &rstd_tensor, const BaseTensorPtr &gamma_opt_tensor, const Int64ImmPtr &num_groups, const BoolImmPtr &dx_is_require, const BoolImmPtr &dgamma_is_require, const BoolImmPtr &dbeta_is_require) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require);
  
  
  MS_EXCEPTION_IF_NULL(primitive());
  std::pair<bool, KernelAttr> kernel_attr_pair;
  if (output_value_simple_info_ == nullptr) {
    kernel_attr_pair = PyBoostUtils::SelectKernel(input_abs_, output_abs_, device_context_, primitive_->name());
  } else {
    AbstractConverter *abs_converter = &kAbstractConverter;
    kernel_attr_pair = PyBoostUtils::SelectKernel(abs_converter, device_context_, primitive_->name(), output_value_simple_info_, dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require);
  }
  if (kernel_attr_pair.first || op_name() == "Cast") {
    // Create device address for input tensors
    auto op = get_op();
    PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor);
  
    // Create device address for output tensors
    PyBoostUtils::PrepareOpOutputs(device_context_, 0, outputs_);
    
    ProfileMemoryInfo();
  
    // Async
    PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([this, op, dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
  
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      // Get inputs kernel tensors, the not-tensor value will malloc here
      const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require);
  
      // Get outputs kernel tensors
      const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);
  
      // Launch kernel
      PyBoostUtils::LaunchKernel(primitive(), op->device_context(), input_address_info, output_address_info);
    }));
    MS_LOG(DEBUG) << op_name() << " call end";
    return std::make_tuple(outputs_[0],outputs_[1],outputs_[2]);
  } else {
    auto &select_kernel = kernel_attr_pair.second;
    const auto &real_dy_tensor = PyBoostUtils::CastTensor(dy_tensor, select_kernel.input_type()[0].dtype, "CPU");
    const auto &real_x_tensor = PyBoostUtils::CastTensor(x_tensor, select_kernel.input_type()[1].dtype, "CPU");
    const auto &real_mean_tensor = PyBoostUtils::CastTensor(mean_tensor, select_kernel.input_type()[2].dtype, "CPU");
    const auto &real_rstd_tensor = PyBoostUtils::CastTensor(rstd_tensor, select_kernel.input_type()[3].dtype, "CPU");
    const auto &real_gamma_opt_tensor = PyBoostUtils::CastTensor(gamma_opt_tensor, select_kernel.input_type()[4].dtype, "CPU");
    const auto &op = CREATE_PYBOOST_OP(GroupNormGrad, "CPU");
    (void)op->Call(real_dy_tensor, real_x_tensor, real_mean_tensor, real_rstd_tensor, real_gamma_opt_tensor, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require);
    std::vector<TypeId> output_types;
    for (auto &tensor : outputs()) {
      (void)output_types.emplace_back(tensor->data_type());
    }
    const auto &real_output = PyBoostUtils::CastTensor(op->outputs(), output_types, "CPU");
    set_outputs(real_output);
    return std::make_tuple(outputs_[0],outputs_[1],outputs_[2]);
  }
}
MS_REG_PYBOOST_OP(CPU, GroupNormGrad);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
