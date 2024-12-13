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
#include "kernel/gpu/pyboost/customize/divmod.h"
#include <memory>
#include <utility>
#include "mindspore/ops/kernel/common/pyboost/customize/divmod.h"
#include "mindspore/ccsrc/plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "mindspore/ccsrc/runtime/runtime_conf/runtime_conf.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/gpu/pyboost/pyboost_gpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr DivModGPU::Call(const mindspore::tensor::BaseTensorPtr &input_tensor, const mindspore::tensor::BaseTensorPtr &other_tensor, const std::optional<mindspore::Int64ImmPtr> &rounding_mode) {
    ProfileTrackerTask();
    DivModGPU::Customize(get_op(), input_tensor, other_tensor, rounding_mode);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context_->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(input_tensor, other_tensor, rounding_mode);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(GPU, DivMod);
MS_REG_PYBOOST_GPU_CUSTOM_KERNEL(DivMod);
tensor::BaseTensorPtr DivModGPU::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x_tensor,
                                           const BaseTensorPtr &y_tensor,
                                           const std::optional<Int64ImmPtr> &rounding_mode) {
  DivModCustomize(op, x_tensor, y_tensor, rounding_mode);
  auto sync = runtime::RuntimeConf::GetInstance()->launch_blocking();
  if (sync && !op->device_context()->device_res_manager_->SyncAllStreams()) {
    MS_LOG(EXCEPTION) << "SyncStream failed for op DivMod.";
  }
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
