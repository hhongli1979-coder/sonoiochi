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

#include "plugin/device/cpu/kernel/pyboost/auto_generate/reshape.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/cpu/kernel/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "plugin/device/cpu/kernel/pyboost/customize/reshape.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr ReshapeCPU::Call(const BaseTensorPtr &input_tensor, const ValueTuplePtr &shape) {
    ProfileMemoryInfo();
  
    ReshapeCPUCustomize(get_op(), input_tensor, shape);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(CPU, Reshape);
MS_REG_PYBOOST_CPU_CUSTOM_KERNEL(Reshape);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
