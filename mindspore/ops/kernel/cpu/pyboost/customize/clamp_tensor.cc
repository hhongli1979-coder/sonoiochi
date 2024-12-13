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

#include "kernel/cpu/pyboost/customize/clamp_tensor.h"
#include "kernel/cpu/cpu_kernel.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "kernel/common/pyboost/customize/op_common.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/cpu/pyboost/pyboost_cpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr ClampTensorCPU::Call(const mindspore::tensor::BaseTensorPtr &input_tensor, const std::optional<mindspore::tensor::BaseTensorPtr> &min_tensor, const std::optional<mindspore::tensor::BaseTensorPtr> &max_tensor) {
    ProfileTrackerTask();
    ClampTensorCPU::Customize(get_op(), input_tensor, min_tensor, max_tensor);
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(input_tensor, min_tensor, max_tensor);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(CPU, ClampTensor);
MS_REG_PYBOOST_CPU_CUSTOM_KERNEL(ClampTensor);
tensor::BaseTensorPtr ClampTensorCPU::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x_tensor,
                                              const std::optional<BaseTensorPtr> &min,
                                              const std::optional<BaseTensorPtr> &max) {
  auto output_tensor = ClampTensorCustomizeCall(op, x_tensor, min, max, "CPU");
  return output_tensor;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
