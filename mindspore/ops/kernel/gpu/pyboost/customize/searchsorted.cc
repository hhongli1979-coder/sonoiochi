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

#include "kernel/gpu/pyboost/customize/searchsorted.h"
#include <memory>
#include <utility>
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "runtime/runtime_conf/runtime_conf.h"
#include "mindspore/ops/kernel/common/pyboost/customize/searchsorted.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/gpu/pyboost/pyboost_gpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr SearchSortedGPU::Call(const mindspore::tensor::BaseTensorPtr &sorted_sequence_tensor, const mindspore::tensor::BaseTensorPtr &values_tensor, const std::optional<mindspore::tensor::BaseTensorPtr> &sorter_tensor, const mindspore::Int64ImmPtr &dtype, const mindspore::BoolImmPtr &right) {
    ProfileTrackerTask();
    SearchSortedGPU::Customize(get_op(), sorted_sequence_tensor, values_tensor, sorter_tensor, dtype, right);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context_->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(sorted_sequence_tensor, values_tensor, sorter_tensor, dtype, right);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(GPU, SearchSorted);
MS_REG_PYBOOST_GPU_CUSTOM_KERNEL(SearchSorted);
tensor::BaseTensorPtr SearchSortedGPU::Customize(const std::shared_ptr<OpRunner> &op,
                                                 const BaseTensorPtr &sorted_sequence, const BaseTensorPtr &values,
                                                 const std::optional<BaseTensorPtr> &sorter, const Int64ImmPtr &dtype,
                                                 const BoolImmPtr &right) {
  MS_LOG(DEBUG) << "SearchSorted call start";
  (void)SearchSortedCustomizeCall(op, sorted_sequence, values, sorter, dtype, right);
  auto sync = runtime::RuntimeConf::GetInstance()->launch_blocking();
  if (sync && !op->device_context()->device_res_manager_->SyncAllStreams()) {
    MS_LOG(EXCEPTION) << "SyncStream failed for op SearchSorted.";
  }
  MS_LOG(DEBUG) << "SearchSorted call end";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
