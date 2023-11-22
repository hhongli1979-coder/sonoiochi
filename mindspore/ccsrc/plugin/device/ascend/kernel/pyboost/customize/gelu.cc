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

#include "plugin/device/ascend/kernel/pyboost/customize/gelu.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/kernel/pyboost/auto_generate/sqrt.h"
#include "plugin/device/ascend/kernel/pyboost/auto_generate/div.h"
#include "plugin/device/ascend/kernel/pyboost/auto_generate/erf.h"
#include "plugin/device/ascend/kernel/pyboost/auto_generate/mul.h"
#include "plugin/device/ascend/kernel/pyboost/auto_generate/add.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {

tensor::TensorPtr GeLuAscendCall(const device::DeviceContext *device_context, const TensorPtr &x_tensor,
                                 const std::string &approximate_imm, const std::vector<tensor::TensorPtr> &outputs) {
  MS_LOG(DEBUG) << "Call start";
  const auto &add = CREATE_PYBOOST_OP(Add, device_context->device_context_key_.device_name_);
  const auto &div = CREATE_PYBOOST_OP(Div, device_context->device_context_key_.device_name_);
  const auto &erf = CREATE_PYBOOST_OP(Erf, device_context->device_context_key_.device_name_);
  const auto &mul = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);

  auto sqrt2_tensor = std::make_shared<tensor::Tensor>(M_SQRT2);
  auto one_tensor = std::make_shared<tensor::Tensor>(1);
  auto one_two_tensor = std::make_shared<tensor::Tensor>(0.5);
  auto one_scalar = std::make_shared<Int64Imm>(1);
  const auto &temp = add->Call(erf->Call(div->Call(x_tensor, sqrt2_tensor)), one_tensor, one_scalar);
  return mul->Call(mul->Call(x_tensor, temp), one_two_tensor);
}
}  // namespace

tensor::TensorPtr GeLuAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor,
                                      const StringImmPtr &approximate) {
  OpRunner::InferOpOutput(op, x_tensor, approximate);
  // Convert ValuePtr to c++ scalar
  auto approximate_imm = GetValue<string>(approximate);
  if (approximate_imm == "tanh") {
    // Async
    DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>([op, x_tensor, approximate_imm]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      (void)runtime::DeviceAddressUtils::CreateInputAddress(device_context, x_tensor, "x_tensor");

      // Malloc for output tensors
      PrepareOpOutputs(device_context, outputs, op->device_sync_promises());

      auto stream_ptr = device::ascend::AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
      LAUNCH_ACLNN(aclnnGelU, device_context, stream_ptr, x_tensor, approximate_imm, outputs[0]);
      MS_LOG(DEBUG) << "Launch end";
    }));
  } else {
    // Async
    DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>([op, x_tensor, approximate_imm]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      (void)runtime::DeviceAddressUtils::CreateInputAddress(device_context, x_tensor, "x_tensor");
      // Malloc for output tensors
      PrepareOpOutputs(device_context, outputs, op->device_sync_promises());
      const auto &output = GeLuAscendCall(device_context, x_tensor, approximate_imm, outputs);
      op->device_sync_promises()[0]->SetValue(
        std::make_shared<pynative::DeviceAddressFutureData>(output->device_address(), nullptr));
    }));
  }
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
