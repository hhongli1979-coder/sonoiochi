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

#include "kernel/gpu/pyboost/customize/inner_comm_reduce_scatter.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/common/pyboost/customize/op_common.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "kernel/gpu/pyboost/pyboost_gpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr InnerCommReduceScatterGPU::Call(const mindspore::tensor::BaseTensorPtr &input_tensor, const mindspore::Int64ImmPtr &rank_size, const mindspore::StringImmPtr &op_type, const mindspore::StringImmPtr &group) {
    ProfileTrackerTask();
    InnerCommReduceScatterGPU::Customize(get_op(), input_tensor, rank_size, op_type, group);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context_->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(input_tensor, rank_size, op_type, group);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(GPU, InnerCommReduceScatter);
MS_REG_PYBOOST_GPU_CUSTOM_KERNEL(InnerCommReduceScatter);
void InnerCommReduceScatterGPU::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                          const Int64ImmPtr &rank_size, const StringImmPtr &op_type,
                                          const StringImmPtr &group) {
  CommonCommFunc(op, input_tensor, nullptr, nullptr);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
