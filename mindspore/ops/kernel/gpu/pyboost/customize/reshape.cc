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

#include "kernel/gpu/pyboost/customize/reshape.h"
#include "kernel/common/pyboost/customize/reshape.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "kernel/gpu/pyboost/pyboost_gpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr ReshapeGPU::Call(const mindspore::tensor::BaseTensorPtr &input_tensor, const mindspore::ValueTuplePtr &shape) {
    ProfileTrackerTask();
    ReshapeGPU::Customize(get_op(), input_tensor, shape);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context_->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(input_tensor, shape);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(GPU, Reshape);
MS_REG_PYBOOST_GPU_CUSTOM_KERNEL(Reshape);
tensor::BaseTensorPtr ReshapeGPU::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                            const ValueTuplePtr &shape) {
  MS_LOG(DEBUG) << "Call start";
  return ReshapeCustomize(op, input_tensor, shape, op->device_context()->device_context_key_.device_name_);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
