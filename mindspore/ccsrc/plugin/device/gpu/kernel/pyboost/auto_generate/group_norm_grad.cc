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

#include "plugin/device/gpu/kernel/pyboost/auto_generate/group_norm_grad.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "plugin/device/gpu/kernel/pyboost/pyboost_gpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> GroupNormGradGPU::Call(const BaseTensorPtr &dy_tensor, const BaseTensorPtr &x_tensor, const BaseTensorPtr &mean_tensor, const BaseTensorPtr &rstd_tensor, const BaseTensorPtr &gamma_opt_tensor, const Int64ImmPtr &num_groups, const BoolImmPtr &dx_is_require, const BoolImmPtr &dgamma_is_require, const BoolImmPtr &dbeta_is_require) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require);
  
  
  
  auto op = get_op();
  // Create device address for input tensors
  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor);
  
  // Create device address for output tensors
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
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
  return std::make_tuple(outputs_[0],outputs_[1],outputs_[2]);
}
MS_REG_PYBOOST_OP(GPU, GroupNormGrad);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
