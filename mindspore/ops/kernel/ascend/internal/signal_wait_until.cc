/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/internal/signal_wait_until.h"


#include <memory>
#include "include/runtime/hardware_abstract/kernel_base/kernel.h"

namespace mindspore {
namespace kernel {
internal::InternalOpPtr InternalSignalWaitUntil::CreateKernel(const internal::InputsImmutableInfoList &inputs_ii,
                                                   const internal::OutputsImmutableInfoList &outputs_ii,
                                                   const std::vector<KernelTensor *> &ms_inputs,
                                                   const std::vector<KernelTensor *> &ms_outputs) {
  param_.compare_op = ms_inputs[4]->GetValueWithCheck<int64_t>();
  return internal::CreateSignalWaitUntilOp(inputs_ii, outputs_ii,param_, internal::kInternalSignalWaitUntilOpName);
}

MS_INTERNAL_KERNEL_FACTORY_REG(SignalWaitUntil, internal::kInternalSignalWaitUntilOpName, InternalSignalWaitUntil);
REG_MS_TO_INTERNAL_IN_TENSOR_IDX_MAP(SignalWaitUntil, INPUT_NUM_4, INDEX_0, INDEX_1, INDEX_2, INDEX_3);

}  // namespace kernel
}  // namespace mindspore
