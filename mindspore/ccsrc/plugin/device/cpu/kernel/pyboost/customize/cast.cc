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

#include "plugin/device/cpu/kernel/pyboost/customize/cast.h"

#include <vector>
#include "ir/scalar.h"
#include "ir/value.h"
#include "ir/tensor.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "mindspore/core/ops/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
void CastCPUCall(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor, const Int64ImmPtr &dtype) {
  OpRunner::InferOpOutput(op, input_tensor, dtype);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Sync
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, dtype]() {
    MS_LOG(DEBUG) << "For 'Cast', the cpu task start";
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    PyBoostUtils::MallocOpInputs(device_context, input_tensor);
    PyBoostUtils::MallocOpOutputs(device_context, outputs);

    const auto &input_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), input_tensor, dtype);
    const auto &output_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);

    PyBoostUtils::LaunchKernel(op->primitive(), device_context, input_address_info, output_address_info);
    MS_LOG(DEBUG) << "For 'Cast', the cpu task end";
  }));
}
}  // namespace
void CastCPUCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                      const Int64ImmPtr &dtype) {
  MS_LOG(DEBUG) << "Cast call start";

  // Convert ValuePtr to c++ scalar
  TypeId dtype_imm = static_cast<TypeId>(GetValue<int64_t>(dtype));
  if (input_tensor->Dtype()->type_id() == dtype_imm) {
    op->GenerateInputAbstract(input_tensor, dtype);
    op->set_outputs({input_tensor});
    op->SetOutputAbstract();
    return;
  }
  CastCPUCall(op, input_tensor, dtype);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
