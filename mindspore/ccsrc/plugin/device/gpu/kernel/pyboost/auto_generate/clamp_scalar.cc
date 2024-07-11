/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/pyboost/auto_generate/clamp_scalar.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "plugin/device/gpu/kernel/pyboost/pyboost_gpu_custom_kernel_register.h"
#include "plugin/device/gpu/kernel/pyboost/customize/clamp_scalar.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr ClampScalarGPU::Call(const BaseTensorPtr &input_tensor, const std::optional<ScalarPtr> &min, const std::optional<ScalarPtr> &max) {
    ProfileMemoryInfo();
    ClampScalarGPUCustomize(get_op(), input_tensor, min, max);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context_->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
    return outputs_[0];
}
MS_REG_PYBOOST_OP(GPU, ClampScalar);
MS_REG_PYBOOST_GPU_CUSTOM_KERNEL(ClampScalar);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
