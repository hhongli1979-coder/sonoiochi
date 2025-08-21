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

#include "kernel/ascend/pyboost/customize/expand_as.h"

#include "mindspore/ops/view/expand_as_strides_calc.h"
#include <memory>
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr ExpandAsAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor,
                                          const TensorPtr &other_tensor) {
  MS_LOG(DEBUG) << "View ExpandAs Call start";
  auto storage_info_list = ops::ExpandAsCalc(op->primitive(), {input_tensor, other_tensor});
  if (!storage_info_list.empty()) {
    // Create device address for input tensors
    tensor::TensorPtrList outputs;
    PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
    PyBoostUtils::CreateOutputTensor(op->device_context(), input_tensor, storage_info_list, &outputs);

    op->set_outputs(outputs);
    // Async
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, other_tensor]() {
      MS_LOG(DEBUG) << "View device task ExpandAs start";
      auto device_context = op->device_context();
      PyBoostUtils::MallocOpInputsForView(device_context, input_tensor);
      MS_LOG(DEBUG) << "View device task ExpandAs end";
    }));
  } else {
    MS_LOG_EXCEPTION << "View unsupported:" << op->primitive()->name() << " or input ERROR";
  }
  MS_LOG(DEBUG) << "View ExpandAs Call end";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
