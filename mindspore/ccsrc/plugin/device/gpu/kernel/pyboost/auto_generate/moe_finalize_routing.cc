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

#include "plugin/device/gpu/kernel/pyboost/auto_generate/moe_finalize_routing.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "plugin/device/gpu/kernel/pyboost/pyboost_gpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr MoeFinalizeRoutingGPU::Call(const BaseTensorPtr &expanded_x_tensor, const BaseTensorPtr &x1_tensor, const std::optional<BaseTensorPtr> &x2_tensor, const std::optional<BaseTensorPtr> &bias_tensor, const std::optional<BaseTensorPtr> &scales_tensor, const std::optional<BaseTensorPtr> &expanded_row_idx_tensor, const std::optional<BaseTensorPtr> &expanded_expert_idx_tensor) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(expanded_x_tensor, x1_tensor, x2_tensor, bias_tensor, scales_tensor, expanded_row_idx_tensor, expanded_expert_idx_tensor);
  
  
  
  auto op = get_op();
  // Create device address for input tensors
  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), expanded_x_tensor, x1_tensor, x2_tensor, bias_tensor, scales_tensor, expanded_row_idx_tensor, expanded_expert_idx_tensor);
  
  // Create device address for output tensors
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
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
  return outputs_[0];
}
MS_REG_PYBOOST_OP(GPU, MoeFinalizeRouting);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
