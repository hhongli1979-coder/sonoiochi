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

#include "plugin/device/cpu/kernel/pyboost/auto_generate/layer_norm_ext.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/cpu/kernel/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "plugin/device/cpu/kernel/pyboost/customize/layer_norm_ext.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> LayerNormExtCPU::Call(const BaseTensorPtr &input_tensor, const ValueTuplePtr &normalized_shape, const std::optional<BaseTensorPtr> &weight_tensor, const std::optional<BaseTensorPtr> &bias_tensor, const FP32ImmPtr &eps) {
    ProfileMemoryInfo();
  
    LayerNormExtCPUCustomize(get_op(), input_tensor, normalized_shape, weight_tensor, bias_tensor, eps);
    return std::make_tuple(outputs_[0],outputs_[1],outputs_[2]);
}
MS_REG_PYBOOST_OP(CPU, LayerNormExt);
MS_REG_PYBOOST_CPU_CUSTOM_KERNEL(LayerNormExt);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
