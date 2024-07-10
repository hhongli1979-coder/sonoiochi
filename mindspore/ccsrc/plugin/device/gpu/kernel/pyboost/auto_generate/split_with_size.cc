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

#include "plugin/device/gpu/kernel/pyboost/auto_generate/split_with_size.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "plugin/device/gpu/kernel/pyboost/pyboost_gpu_custom_kernel_register.h"
#include "mindspore/core/ops/view/split_with_size_strides_calc.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<tensor::BaseTensorPtr> SplitWithSizeGPU::Call(const BaseTensorPtr &input_x_tensor, const ValueTuplePtr &split_sections, const Int64ImmPtr &axis) {
    MS_LOG(DEBUG) << "View SplitWithSize Call start";
    auto storage_info_list = ops::SplitWithSizeCalc(primitive_, {input_x_tensor, split_sections, axis});
    if (!storage_info_list.empty()) {
      auto op = get_op();
      // Create device address for input tensors
      PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), input_x_tensor);
      PyBoostUtils::CreateOutputTensor(device_context_, input_x_tensor, storage_info_list, &outputs_);
  
      ProfileMemoryInfo();
      // Async
      PyBoostUtils::DispatchRun(
        std::make_shared<runtime::PyBoostDeviceTask>(
          [op, input_x_tensor](){
            MS_LOG(DEBUG) << "View device task SplitWithSize start";
            auto device_context = op->device_context();
            PyBoostUtils::MallocOpInputsForView(device_context, input_x_tensor);
            MS_LOG(DEBUG) << "View device task SplitWithSize end";
          }
        )
      );
  
      GenerateInputAbstract(input_x_tensor, split_sections, axis);
      // Stub tensor need output abstract
      SetOutputTupleAbstract();
    } else {
      MS_LOG_EXCEPTION << "View unsupported:" << primitive_->name() <<" or input ERROR";
    }
    MS_LOG(DEBUG) << "View SplitWithSize Call end";
    return outputs_;
}
MS_REG_PYBOOST_OP(GPU, SplitWithSize);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
