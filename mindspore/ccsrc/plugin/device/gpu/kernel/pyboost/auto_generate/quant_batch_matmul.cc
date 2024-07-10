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

#include "plugin/device/gpu/kernel/pyboost/auto_generate/quant_batch_matmul.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "plugin/device/gpu/kernel/pyboost/pyboost_gpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr QuantBatchMatmulGPU::Call(const BaseTensorPtr &x1_tensor, const BaseTensorPtr &x2_tensor, const BaseTensorPtr &scale_tensor, const std::optional<BaseTensorPtr> &offset_tensor, const std::optional<BaseTensorPtr> &bias_tensor, const BoolImmPtr &transpose_x1, const BoolImmPtr &transpose_x2, const Int64ImmPtr &dtype) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(x1_tensor, x2_tensor, scale_tensor, offset_tensor, bias_tensor, transpose_x1, transpose_x2, dtype);
  
  
  
  auto op = get_op();
  // Create device address for input tensors
  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), x1_tensor, x2_tensor, scale_tensor, offset_tensor, bias_tensor);
  
  // Create device address for output tensors
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
  ProfileMemoryInfo();
  // Async
  PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>([this, op, x1_tensor, x2_tensor, scale_tensor, offset_tensor, bias_tensor, transpose_x1, transpose_x2, dtype]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
  
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, x1_tensor, x2_tensor, scale_tensor, offset_tensor, bias_tensor);
  
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
    // Get inputs kernel tensors, the not-tensor value will malloc here
    const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), x1_tensor, x2_tensor, scale_tensor, offset_tensor, bias_tensor, transpose_x1, transpose_x2, dtype);
  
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
MS_REG_PYBOOST_OP(GPU, QuantBatchMatmul);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
