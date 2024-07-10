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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/topk_ext.h"
#include "ops/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr> TopkExtAscend::Call(const BaseTensorPtr &input_tensor, const Int64ImmPtr &k, const Int64ImmPtr &dim, const BoolImmPtr &largest, const BoolImmPtr &sorted) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(input_tensor, k, dim, largest, sorted);
  // ValueTuple to std::vector
  
  // Convert ValuePtr to c++ scalar
  // Convert ValuePtr to c++ scalar
  auto k_imm = GetValue<int64_t>(k);
  auto dim_imm = GetValue<int64_t>(dim);
  auto largest_imm = GetValue<bool>(largest);
  auto sorted_imm = GetValue<bool>(sorted);
  
  auto op = get_op();
  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), input_tensor);
  
  
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
  ProfileMemoryInfo();
  
  // Async
  PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>(
    [op, input_tensor, k_imm, dim_imm, largest_imm, sorted_imm]() {
      MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, input_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      LAUNCH_ACLNN(aclnnTopk, device_context, op->stream_id(), input_tensor, k_imm, dim_imm, largest_imm, sorted_imm, outputs[0],outputs[1]);
      MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
    }
  )
  );
  return std::make_tuple(outputs_[0],outputs_[1]);
}
MS_REG_PYBOOST_OP(Ascend, TopkExt);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
