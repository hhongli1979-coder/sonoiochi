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
 * limitations under the License.plugin/device/cpu/hal/device
 */

#include "kernel/gpu/pyboost/customize/grouped_matmul.h"
#include <memory>
#include <functional>
#include "kernel/common/pyboost/pyboost_utils.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "kernel/gpu/pyboost/pyboost_gpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<mindspore::tensor::BaseTensorPtr> GroupedMatmulGPU::Call(const mindspore::ValueTuplePtr &x_tensor_list, const mindspore::ValueTuplePtr &weight_tensor_list, const std::optional<mindspore::ValueTuplePtr> &bias_tensor_list, const std::optional<mindspore::ValueTuplePtr> &scale_tensor_list, const std::optional<mindspore::ValueTuplePtr> &offset_tensor_list, const std::optional<mindspore::ValueTuplePtr> &antiquant_scale_tensor_list, const std::optional<mindspore::ValueTuplePtr> &antiquant_offset_tensor_list, const std::optional<mindspore::tensor::BaseTensorPtr> &group_list_tensor, const mindspore::Int64ImmPtr &split_item, const mindspore::Int64ImmPtr &group_type) {
    ProfileTrackerTask();
    GroupedMatmulGPU::Customize(get_op(), x_tensor_list, weight_tensor_list, bias_tensor_list, scale_tensor_list, offset_tensor_list, antiquant_scale_tensor_list, antiquant_offset_tensor_list, group_list_tensor, split_item, group_type);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context_->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(x_tensor_list, weight_tensor_list, bias_tensor_list, scale_tensor_list, offset_tensor_list, antiquant_scale_tensor_list, antiquant_offset_tensor_list, group_list_tensor, split_item, group_type);
    ProfileTrackerOutput(outputs_);
    return outputs_;
}
MS_REG_PYBOOST_OP(GPU, GroupedMatmul);
MS_REG_PYBOOST_GPU_CUSTOM_KERNEL(GroupedMatmul);
void GroupedMatmulGPU::Customize(const std::shared_ptr<OpRunner> &op, const ValueTuplePtr &x_tensor_list,
                                 const ValueTuplePtr &weight_tensor_list,
                                 const std::optional<ValueTuplePtr> &bias_tensor_list,
                                 const std::optional<ValueTuplePtr> &scale_tensor_list,
                                 const std::optional<ValueTuplePtr> &offset_tensor_list,
                                 const std::optional<ValueTuplePtr> &antiquant_scale_tensor_list,
                                 const std::optional<ValueTuplePtr> &antiquant_offset_tensor_list,
                                 const std::optional<BaseTensorPtr> &group_list, const Int64ImmPtr &split_item,
                                 const Int64ImmPtr &group_type) {
  MS_LOG(DEBUG) << "Call start";

  MS_LOG(DEBUG) << "Launch end";
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
