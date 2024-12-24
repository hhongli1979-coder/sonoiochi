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

#include "kernel/gpu/pyboost/customize/meshgrid.h"
#include <memory>
#include <utility>
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "mindspore/ops/kernel/common/pyboost/customize/meshgrid.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/gpu/pyboost/pyboost_gpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<mindspore::tensor::BaseTensorPtr> MeshgridGPU::Call(const mindspore::ValueTuplePtr &inputs_tensor_list, const mindspore::Int64ImmPtr &indexing) {
    ProfileTrackerTask();
    MeshgridGPU::Customize(get_op(), inputs_tensor_list, indexing);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context_->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(inputs_tensor_list, indexing);
    ProfileTrackerOutput(outputs_);
    return outputs_;
}
MS_REG_PYBOOST_OP(GPU, Meshgrid);
MS_REG_PYBOOST_GPU_CUSTOM_KERNEL(Meshgrid);
std::vector<tensor::BaseTensorPtr> MeshgridGPU::Customize(const std::shared_ptr<OpRunner> &op,
                                                          const ValueTuplePtr &tensors_list,
                                                          const Int64ImmPtr &indexing) {
  MS_LOG(DEBUG) << "Meshgrid call start";
  std::vector<tensor::BaseTensorPtr> output = MeshgridCustomizeCall(op, tensors_list, indexing, kGPUDevice);
  MS_LOG(DEBUG) << "Meshgrid call end";
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
