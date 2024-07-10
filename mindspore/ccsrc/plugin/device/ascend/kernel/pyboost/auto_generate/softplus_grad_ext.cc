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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/softplus_grad_ext.h"
#include "ops/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr SoftplusGradExtAscend::Call(const BaseTensorPtr &dout_tensor, const BaseTensorPtr &x_tensor, const ScalarPtr &beta, const ScalarPtr &threshold) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(dout_tensor, x_tensor, beta, threshold);
  // ValueTuple to std::vector
  
  // Convert ValuePtr to c++ scalar
  
  
  auto op = get_op();
  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), dout_tensor, x_tensor);
  
  
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
  ProfileMemoryInfo();
  
  // Async
  PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>(
    [op, dout_tensor, x_tensor, beta, threshold]() {
      MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, dout_tensor, x_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      LAUNCH_ACLNN(aclnnSoftplusBackward, device_context, op->stream_id(), dout_tensor, x_tensor, beta, threshold, outputs[0]);
      MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
    }
  )
  );
  return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, SoftplusGradExt);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
