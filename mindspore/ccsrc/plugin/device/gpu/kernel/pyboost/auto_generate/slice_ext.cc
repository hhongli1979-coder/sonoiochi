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

#include "plugin/device/gpu/kernel/pyboost/auto_generate/slice_ext.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "plugin/device/gpu/kernel/pyboost/pyboost_gpu_custom_kernel_register.h"
#include "mindspore/core/ops/view/slice_ext_strides_calc.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr SliceExtGPU::Call(const BaseTensorPtr &input_tensor, const Int64ImmPtr &dim, const Int64ImmPtr &start, const Int64ImmPtr &end, const Int64ImmPtr &step) {
    MS_LOG(DEBUG) << "View SliceExt Call start";
    auto storage_info_list = ops::SliceExtCalc(primitive_, {input_tensor, dim, start, end, step});
    if (!storage_info_list.empty()) {
      auto op = get_op();
      // Create device address for input tensors
      PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), input_tensor);
      PyBoostUtils::CreateOutputTensor(device_context_, input_tensor, storage_info_list, &outputs_);
  
      ProfileMemoryInfo();
      // Async
      PyBoostUtils::DispatchRun(
        std::make_shared<runtime::PyBoostDeviceTask>(
          [op, input_tensor](){
            MS_LOG(DEBUG) << "View device task SliceExt start";
            auto device_context = op->device_context();
            PyBoostUtils::MallocOpInputsForView(device_context, input_tensor);
            MS_LOG(DEBUG) << "View device task SliceExt end";
          }
        )
      );
  
      GenerateInputAbstract(input_tensor, dim, start, end, step);
      // Stub tensor need output abstract
      SetOutputAbstract();
    } else {
      MS_LOG_EXCEPTION << "View unsupported:" << primitive_->name() <<" or input ERROR";
    }
    MS_LOG(DEBUG) << "View SliceExt Call end";
    return outputs_[0];
}
MS_REG_PYBOOST_OP(GPU, SliceExt);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
