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

#include "kernel/ascend/pyboost/customize/aminmax.h"
#include <memory>
#include <tuple>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr> AminmaxAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                                                const BaseTensorPtr &input_tensor,
                                                                                const std::optional<Int64ImmPtr> &dim,
                                                                                const BoolImmPtr &keepdim) {
  MS_LOG(DEBUG) << op->primitive()->name() << " call start";
  OpRunner::InferOpOutput(op, input_tensor, dim, keepdim);

  std::vector<int64_t> dims;
  std::vector<ValuePtr> dim_list;
  if (dim.has_value()) {
    dims.emplace_back(GetValue<int64_t>(dim.value()));
  } else {
    for (int64_t i = 0; i < input_tensor->DataDim(); i++) {
      dims.emplace_back(i);
    }
  }

  auto keepdim_imm = GetValue<bool>(keepdim);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, dims, keepdim_imm]() {
    MS_LOG(DEBUG) << "Run device task " << op->primitive()->name() << " end";
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, input_tensor);
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);

    LAUNCH_ACLNN(aclnnAminmax, device_context, op->stream_id(), input_tensor, dims, keepdim_imm, outputs[0],
                 outputs[1]);
    MS_LOG(DEBUG) << "Run device task " << op->primitive()->name() << " end";
  }));

  return std::make_tuple(op->outputs()[0], op->outputs()[1]);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
