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

#include "kernel/ascend/internal/pyboost/signal_op.h"

#include "mindspore/ccsrc/include/runtime/hardware_abstract/kernel_base/kernel.h"

namespace mindspore {
namespace kernel {
internal::InternalOpPtr SignalOp::CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                                      const internal::OutputsImmutableInfoList &outputs) {
  return internal::CreateSignalOpOp(inputs, outputs, param_, internal::kInternalSignalOpOpName);
}

void SignalOp::Call(const std::shared_ptr<pyboost::OpRunner> &op, const uint64_t &op_key, const uint64_t &tiling_key, const TensorPtr &signal_tensor, const TensorPtr &signal_offset_tensor, 
                    const TensorPtr &signal_value_tensor, const int64_t &signal_op, const int64_t &target_pe) {
  TensorPtrList inputs = {
    signal_tensor,signal_offset_tensor,signal_value_tensor};
  TensorPtrList outputs = op->outputs();
  op->output(kIndex0)->set_device_address(signal_tensor->device_address());
  TransInternalShapes(inputs, {});
  param_.signal_op = signal_op;
  param_.target_pe = target_pe;
  GetOrCreateKernel(op, op_key, tiling_key, inputs, {});
  LAUNCH_INTERNAL(kernel_name_, op, internal_op_, inputs, {}, tiling_info_);
}
MS_INTERNAL_KERNEL_INFO_FACTORY_REG(SignalOp, SignalOp);
}  // namespace kernel
}  // namespace mindspore
