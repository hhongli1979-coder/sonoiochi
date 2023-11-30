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

OpPtr GeLuAscendCall(const device::DeviceContext *device_context, const TensorPtr &x_tensor) {
  const auto &add = CREATE_PYBOOST_OP(Add, device_context->device_context_key_.device_name_);
  add->set_primitive(prim::kPrimAddExt);
  const auto &div = CREATE_PYBOOST_OP(Div, device_context->device_context_key_.device_name_);
  div->set_primitive(prim::kPrimDiv);
  const auto &erf = CREATE_PYBOOST_OP(Erf, device_context->device_context_key_.device_name_);
  erf->set_primitive(prim::kPrimErf);
  const auto &sqrt = CREATE_PYBOOST_OP(Sqrt, device_context->device_context_key_.device_name_);
  sqrt->set_primitive(prim::kPrimSqrt);
  const auto &mul_a = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_a->set_primitive(prim::kPrimMul);
  const auto &mul_b = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_b->set_primitive(prim::kPrimMul);

  const auto &sqrt2_tensor = sqrt->Call(std::make_shared<tensor::Tensor>(2, x_tensor->Dtype()));
  auto one_tensor = std::make_shared<tensor::Tensor>(1, x_tensor->Dtype());
  auto half_tensor = std::make_shared<tensor::Tensor>(0.5, x_tensor->Dtype());
  auto one_scalar = std::make_shared<FP32Imm>(1);
  const auto &temp = add->Call(erf->Call(div->Call(x_tensor, sqrt2_tensor)), one_tensor, one_scalar);
  mul_b->Call(mul_a->Call(x_tensor, temp), half_tensor);
  return mul_b;
}
}  // namespace

void GeLuAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor,
                         const StringImmPtr &approximate) {
  MS_LOG(DEBUG) << "Call start";
  // Convert ValuePtr to c++ scalar
  auto approximate_imm = GetValue<string>(approximate);
  if (approximate_imm == "tanh") {
    OpRunner::InferOpOutput(op, x_tensor, approximate);
    runtime::DeviceAddressUtils::CreateInputAddress(op->device_context(), x_tensor, "x_tensor");
    PrepareOpOutputs(op->device_context(), op->outputs());
    // Async
    DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>([op, x_tensor]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      runtime::DeviceAddressUtils::MallocForInput(device_context, x_tensor, "x_tensor");
      // Malloc for output tensors
      MallocOpOutputs(device_context, outputs);
      auto stream_ptr = device::ascend::AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
      LAUNCH_ACLNN(aclnnGelu, device_context, stream_ptr, x_tensor, outputs[0]);
      MS_LOG(DEBUG) << "Launch end";
    }));
  } else {
    auto device_context = op->device_context();
    const auto &output = GeLuAscendCall(device_context, x_tensor);
    op->set_input_abs({x_tensor->ToAbstract(), approximate->ToAbstract()});
    op->set_output_abs(output->output_abs());
    op->SetOutput(output->outputs());
    MS_LOG(DEBUG) << "Launch end";
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
