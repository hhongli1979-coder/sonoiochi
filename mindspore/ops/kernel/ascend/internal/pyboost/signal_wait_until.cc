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

#include "kernel/ascend/internal/pyboost/signal_wait_until.h"

#include "mindspore/ccsrc/include/runtime/hardware_abstract/kernel_base/kernel.h"

namespace mindspore {
namespace kernel {
internal::InternalOpPtr SignalWaitUntil::CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                                      const internal::OutputsImmutableInfoList &outputs) {
  return internal::CreateSignalWaitUntilOp(inputs, outputs, param_, internal::kInternalSignalWaitUntilOpName);
}

void SignalWaitUntil::Call(const std::shared_ptr<pyboost::OpRunner> &op, const uint64_t &op_key, const uint64_t &tiling_key, const TensorPtr &depend_target, const TensorPtr &signal, const TensorPtr &signal_offset, const TensorPtr &compare_value, const int64_t &compare_op) {
  TensorPtrList inputs = {
    depend_target, signal, signal_offset, compare_value};
  TensorPtrList outputs = op->outputs();
  op->output(kIndex0)->set_device_address(depend_target->device_address());
  TransInternalShapes(inputs, {});
  param_.compare_op = compare_op;
  GetOrCreateKernel(op, op_key, tiling_key, inputs, {});
  LAUNCH_INTERNAL(kernel_name_, op, internal_op_, inputs, {}, tiling_info_);
}
MS_INTERNAL_KERNEL_INFO_FACTORY_REG(SignalWaitUntil, SignalWaitUntil);
}  // namespace kernel
}  // namespace mindspore
