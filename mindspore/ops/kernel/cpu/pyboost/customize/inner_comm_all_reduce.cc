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
#include "kernel/cpu/pyboost/customize/inner_comm_all_reduce.h"
#include <memory>
#include <utility>
#include "kernel/common/pyboost/customize/op_common.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/cpu/pyboost/pyboost_cpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr InnerCommAllReduceCPU::Call(const mindspore::tensor::BaseTensorPtr &input_tensor, const mindspore::StringImmPtr &op_type, const mindspore::StringImmPtr &group) {
    ProfileTrackerTask();
    InnerCommAllReduceCPU::Customize(get_op(), input_tensor, op_type, group);
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(input_tensor, op_type, group);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(CPU, InnerCommAllReduce);
MS_REG_PYBOOST_CPU_CUSTOM_KERNEL(InnerCommAllReduce);
tensor::BaseTensorPtr InnerCommAllReduceCPU::Customize(const std::shared_ptr<OpRunner> &op,
                                                     const BaseTensorPtr &input_tensor, const StringImmPtr &op_type,
                                                     const StringImmPtr &group) {
  CommonCommFunc(op, input_tensor, nullptr, nullptr);
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
