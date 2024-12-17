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

#include <vector>
#include <memory>
#include "kernel/common/pyboost/pyboost_utils.h"
#include "mindspore/ops/view/cell_backward_hook_strides_calc.h"
#include "mindspore/ops/kernel/common/pyboost/customize/cell_backward_hook.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

void CellBackwardHookCustomizeCall(const std::shared_ptr<OpRunner> &op, const ValueTuplePtr &tensors_list) {
  MS_LOG(DEBUG) << "Cell BackwardHook call start";

  const auto storage_info_list = ops::CellBackwardHookCalc(op->primitive(), tensors_list->value());
  const auto tensor_vector = ConvertValueTupleToVector<tensor::BaseTensorPtr>(tensors_list);
  if (!storage_info_list.empty()) {
    const auto device_context = op->device_context();
    const auto stream_id = op->stream_id();
    auto outputs = vector<BaseTensorPtr>{};
    // Create device address for input tensors
    PyBoostUtils::PrepareOpInputs(device_context, stream_id, tensor_vector);
    for (size_t i = 0; i < tensor_vector.size(); i++) {
      PyBoostUtils::CreateOutputTensor(device_context, tensor_vector[i], storage_info_list[i], &outputs);
    }
    op->set_outputs(outputs);

    // Async
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, tensor_vector]() {
      MS_LOG(DEBUG) << "View device task Cell Backward Hook start";
      auto device_context = op->device_context();
      PyBoostUtils::MallocOpInputsForView(device_context, tensor_vector);
      MS_LOG(DEBUG) << "View device task Cell Backward Hook end";
    }));
  } else {
    MS_LOG(EXCEPTION) << "View unsupported:" << op->primitive()->name() << " or input ERROR";
  }

  MS_LOG(DEBUG) << "Cell BackwardHook call end";
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
