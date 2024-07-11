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

#include "plugin/device/gpu/kernel/pyboost/auto_generate/batch_norm_grad_ext.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "plugin/device/gpu/kernel/pyboost/pyboost_gpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> BatchNormGradExtGPU::Call(const BaseTensorPtr &dout_tensor, const BaseTensorPtr &input_tensor, const BaseTensorPtr &weight_tensor, const BaseTensorPtr &running_mean_tensor, const BaseTensorPtr &running_var_tensor, const BaseTensorPtr &saved_mean_tensor, const BaseTensorPtr &saved_rstd_tensor, const BoolImmPtr &training, const FP32ImmPtr &eps) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(dout_tensor, input_tensor, weight_tensor, running_mean_tensor, running_var_tensor, saved_mean_tensor, saved_rstd_tensor, training, eps);
  
  
  
  auto op = get_op();
  // Create device address for input tensors
  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), dout_tensor, input_tensor, weight_tensor, running_mean_tensor, running_var_tensor, saved_mean_tensor, saved_rstd_tensor);
  
  // Create device address for output tensors
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
  ProfileMemoryInfo();
  // Async
  PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>([this, op, dout_tensor, input_tensor, weight_tensor, running_mean_tensor, running_var_tensor, saved_mean_tensor, saved_rstd_tensor, training, eps]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
  
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, dout_tensor, input_tensor, weight_tensor, running_mean_tensor, running_var_tensor, saved_mean_tensor, saved_rstd_tensor);
  
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
    // Get inputs kernel tensors, the not-tensor value will malloc here
    const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), dout_tensor, input_tensor, weight_tensor, running_mean_tensor, running_var_tensor, saved_mean_tensor, saved_rstd_tensor, training, eps);
  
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
MS_REG_PYBOOST_OP(GPU, BatchNormGradExt);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
