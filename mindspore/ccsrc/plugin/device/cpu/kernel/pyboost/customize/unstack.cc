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

#include "plugin/device/cpu/kernel/pyboost/customize/unstack.h"

#include <vector>
#include "ir/scalar.h"
#include "ir/value.h"
#include "ir/tensor.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "mindspore/core/ops/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"
#include "mindspore/core/ops/view/unstack_strides_calc.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<tensor::BaseTensorPtr> UnstackCPUCustomize(const std::shared_ptr<OpRunner> &op,
                                                       const BaseTensorPtr &x_tensor, const Int64ImmPtr &axis,
                                                       const std::optional<Int64ImmPtr> &num) {
  MS_LOG(DEBUG) << "View Unstack Call start";
  auto primitive_ = op->primitive();
  auto storage_info_list = ops::UnstackCalc(primitive_, {x_tensor, axis});
  if (!storage_info_list.empty()) {
    std::vector<tensor::BaseTensorPtr> outputs;
    PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x_tensor);
    PyBoostUtils::CreateOutputTensor(op->device_context(), x_tensor, storage_info_list, &outputs);
    op->set_outputs(outputs);

    // Sync
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, x_tensor]() {
      MS_LOG(DEBUG) << "View device task Unstack start";
      auto device_context = op->device_context();
      PyBoostUtils::MallocOpInputs(device_context, x_tensor);
      MS_LOG(DEBUG) << "View device task Unstack end";
    }));

    op->SetOutputTupleAbstract();
  } else {
    MS_LOG_EXCEPTION << "View unsupported:" << primitive_->name() << " or input ERROR";
  }
  MS_LOG(DEBUG) << "View Unstack Call end";
  return op->outputs();
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
