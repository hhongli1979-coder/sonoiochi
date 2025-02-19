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

#include "kernel/ascend/pyboost/customize/range_ext.h"
#include <memory>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

tensor::BaseTensorPtr RangeExtAscendCustomize(const std::shared_ptr<OpRunner> &op, const ScalarPtr &start,
                                              const ScalarPtr &end, const ScalarPtr &step,
                                              const std::optional<Int64ImmPtr> &dtype) {
  OpRunner::InferOpOutput(op, start, end, step, dtype);

  // Convert ValuePtr to c++ scalar
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, start, end, step]() {
    MS_LOG(DEBUG) << "Run device task RangeExt start";
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(op->device_context(), op->outputs());
    LAUNCH_ACLNN(aclnnRange, device_context, op->stream_id(), start, end, step, outputs[kIndex0]);
    MS_LOG(DEBUG) << "Run device task RangeExt end";
  }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
