/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/pyboost/customize/type_as.h"
#include <memory>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_uvm_interface.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr TypeAsAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor,
                                        const TensorPtr &other_tensor) {
  MS_LOG(DEBUG) << "Call type_as start";
  OpRunner::InferOpOutput(op, input_tensor, other_tensor);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());
  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors

    PyBoostUtils::MallocOpInputs(device_context, input_tensor);

    // Inplace output need be front
    PyBoostUtils::MallocOpOutputs(device_context, outputs);
    // Wait for prefetch to complete
    static bool is_enable_uvm = common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "1";
    if (is_enable_uvm && input_tensor->Size() != 0 && outputs[0]->Size() != 0) {
      auto input_ptr = input_tensor->device_address()->GetMutablePtr();
      auto output_ptr = outputs[0]->device_address()->GetMutablePtr();
      auto stream_ptr = device_context->device_res_manager_->GetStream(op->stream_id());
      MS_EXCEPTION_IF_NULL(stream_ptr);
      device::ascend::AscendUvmInterface::GetInstance().InplaceCopy(output_ptr, input_ptr, input_tensor->Size(),
                                                                    stream_ptr);
    } else {
      LAUNCH_ACLNN(aclnnInplaceCopy, device_context, op->stream_id(), outputs[0], input_tensor);
    }
    MS_LOG(DEBUG) << "Launch type_as end";
  }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
