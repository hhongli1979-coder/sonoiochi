/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/pyboost/customize/all_reduce_mix.h"
#include <cstdint>
#include <memory>
#include <vector>
#include <tuple>
#include <string>
#include "include/common/utils/utils.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "plugin/res_manager/ascend/collective/ascend_collective_comm_lib.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void AllReduceMixAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const TensorPtr &x,
  const StringImmPtr &group, const Int64ImmPtr &reduction) {
  OpRunner::InferOpOutput(op, x, reduction, group);
  // Convert ValuePtr to c++ scalar
  int64_t reduction_imm = GetValue<int64_t>(reduction);
  std::string group_str = GetValue<std::string>(group);
  std::string group_imm = device::ascend::OpApiUtil::GetCommName(group_str);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, x, group_imm, reduction_imm]() {
      MS_LOG(DEBUG) << "Run device task AllReduceMix start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(op->device_context(), x);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(op->device_context(), outputs);
      LAUNCH_ACLNN(aclnnCamAllReduceMix, device_context, op->stream_id(), x, group_imm, reduction_imm,
                   outputs[0]);
      MS_LOG(DEBUG) << "Run device task AllReduceMix end";
    }
  ));
  }
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
