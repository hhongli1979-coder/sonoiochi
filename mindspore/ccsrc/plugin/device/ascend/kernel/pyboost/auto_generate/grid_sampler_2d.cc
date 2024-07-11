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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/grid_sampler_2d.h"
#include "ops/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr GridSampler2DAscend::Call(const BaseTensorPtr &input_x_tensor, const BaseTensorPtr &grid_tensor, const Int64ImmPtr &interpolation_mode, const Int64ImmPtr &padding_mode, const BoolImmPtr &align_corners) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(input_x_tensor, grid_tensor, interpolation_mode, padding_mode, align_corners);
  // ValueTuple to std::vector
  
  // Convert ValuePtr to c++ scalar
  // Convert ValuePtr to c++ scalar
  auto interpolation_mode_imm = GetValue<int64_t>(interpolation_mode);
  auto padding_mode_imm = GetValue<int64_t>(padding_mode);
  auto align_corners_imm = GetValue<bool>(align_corners);
  
  auto op = get_op();
  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), input_x_tensor, grid_tensor);
  
  
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
  ProfileMemoryInfo();
  
  // Async
  PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>(
    [op, input_x_tensor, grid_tensor, interpolation_mode_imm, padding_mode_imm, align_corners_imm]() {
      MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, input_x_tensor, grid_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      LAUNCH_ACLNN(aclnnGridSampler2D, device_context, op->stream_id(), input_x_tensor, grid_tensor, interpolation_mode_imm, padding_mode_imm, align_corners_imm, outputs[0]);
      MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
    }
  )
  );
  return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, GridSampler2D);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
