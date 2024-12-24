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

#include "kernel/cpu/pyboost/customize/identity.h"
#include <memory>
#include <utility>
#include "mindspore/ops/kernel/common/pyboost/customize/identity.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/cpu/pyboost/pyboost_cpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr IdentityCPU::Call(const mindspore::tensor::BaseTensorPtr &input_x_tensor) {
    ProfileTrackerTask();
    IdentityCPU::Customize(get_op(), input_x_tensor);
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(input_x_tensor);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(CPU, Identity);
MS_REG_PYBOOST_CPU_CUSTOM_KERNEL(Identity);
tensor::BaseTensorPtr IdentityCPU::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x_tensor) {
  MS_LOG(DEBUG) << "Identity call start";
  IdentityCustomize(op, x_tensor);
  MS_LOG(DEBUG) << "Identity call end";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
