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

#include "plugin/device/ascend/kernel/pyboost/customize/dropout_ext.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "runtime/device/device_address_utils.h"
#include "transform/graph_ir/op_adapter_base.h"
#include "ops/ops_func_impl/dropout.h"
// #include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr DropoutExtAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x,
                                                const std::optional<FP32ImmPtr> &p,
                                                const std::optional<Int64ImmPtr> &Seed0,
                                                const std::optional<Int64ImmPtr> &Seed1) {
  MS_LOG(ERROR) << "start DropoutAscendCustomize==================================";
  OpRunner::InferOpOutput(op, x, p, Seed0, Seed1);
  // Create device address for input/output tensors.
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());
  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, x, p, Seed0, Seed1]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(op->device_context(), x);
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(op->device_context(), outputs);
    auto p_value = static_cast<double>(p.value()->value());
    auto seed0_value = static_cast<int64_t>(Seed0.value()->value());
    auto seed1_value = static_cast<int64_t>(Seed1.value()->value());
    std::vector<int64_t> x_shape = x->shape();
    MS_LOG(ERROR) << "aclnnDropoutGenMask==================================";
    LAUNCH_ACLNN(aclnnDropoutGenMask, device_context, op->stream_id(), x_shape, p_value, seed0_value, seed1_value,
                 outputs[1]);
    MS_LOG(ERROR) << "aclnnDropoutDoMask==================================";
    LAUNCH_ACLNN(aclnnDropoutDoMask, device_context, op->stream_id(), x, outputs[1], p_value, outputs[0]);
  }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore