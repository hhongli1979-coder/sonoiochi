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

#include <string>
#include <memory>
#include "ops/auto_generate/gen_ops_primitive.h"
#include "plugin/device/gpu/kernel/pyboost/customize/gelu.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/add_ext.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/div.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/erf.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/mul.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/tanh.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/pow.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/sqrt.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/gelu.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {

constexpr double m_sqrt2 = 1.41421356237309504880; /* sqrt(2) */
constexpr double m_2_pi = 0.63661977236758134308;  /* 2/pi */

OpPtr GeLuGPUCallNone(const device::DeviceContext *device_context, const TensorPtr &x_tensor) {
  const auto &add = CREATE_PYBOOST_OP(AddExt, device_context->device_context_key_.device_name_);
  add->set_primitive(prim::kPrimAddExt);
  const auto &div = CREATE_PYBOOST_OP(Div, device_context->device_context_key_.device_name_);
  div->set_primitive(prim::kPrimDiv);
  const auto &erf = CREATE_PYBOOST_OP(Erf, device_context->device_context_key_.device_name_);
  erf->set_primitive(prim::kPrimErf);
  const auto &mul_a = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_a->set_primitive(prim::kPrimMul);
  const auto &mul_b = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_b->set_primitive(prim::kPrimMul);

  auto alpha = std::make_shared<FP32Imm>(1.0);
  auto sqrt2_tensor = std::make_shared<tensor::Tensor>(m_sqrt2, x_tensor->Dtype());
  auto one_tensor = std::make_shared<tensor::Tensor>(1, x_tensor->Dtype());
  auto half_tensor = std::make_shared<tensor::Tensor>(0.5, x_tensor->Dtype());
  const auto &temp = add->Call(erf->Call(div->Call(x_tensor, sqrt2_tensor)), one_tensor, alpha);
  mul_b->Call(mul_a->Call(x_tensor, temp), half_tensor);
  return mul_b;
}

void GeLuGPUCallTanh(const std::shared_ptr<OpRunner> &op, device::DeviceContext *device_context_,
                     const TensorPtr &x_tensor, const StringImmPtr &approximate) {
  MS_LOG(DEBUG) << "gelu[" << approximate << "]"
                << " call start";
  op->InferOutput(x_tensor, approximate);

  // Create device address for input tensors
  PyBoostUtils::PrepareOpInputs(device_context_, x_tensor);

  // Create device address for output tensors
  PyBoostUtils::PrepareOpOutputs(device_context_, op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>([op, x_tensor, approximate]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();

    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, x_tensor);

    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);

    // Get inputs kernel tensors, the not-tensor value will malloc here
    const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->input_abs(), x_tensor);

    // Get outputs kernel tensors
    const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, {op->output_abs()}, outputs);

    auto stream = device::gpu::GPUDeviceManager::GetInstance().GetStream(op->stream_id());
    PyBoostUtils::LaunchKernel(op->primitive(), op->device_context(), input_address_info, output_address_info, stream);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op "
                        << "gelu[" << approximate << "]";
    }
  }));
  MS_LOG(DEBUG) << "gelu[" << approximate << "]"
                << " call end";
}
}  // namespace

void GeLuGPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor, const StringImmPtr &approximate) {
  MS_LOG(DEBUG) << "Call start";
  // Convert ValuePtr to c++ scalar
  auto approximate_imm = GetValue<string>(approximate);

  auto device_context = op->device_context();
  if (approximate_imm == "tanh") {
    GeLuGPUCallTanh(op, device_context, x_tensor, approximate);
    MS_LOG(DEBUG) << "Launch end";
  } else {
    const auto &output = GeLuGPUCallNone(device_context, x_tensor);
    op->set_input_abs({x_tensor->ToAbstract(), approximate->ToAbstract()});
    op->set_output_abs(output->output_abs());
    op->set_outputs(output->outputs());
    MS_LOG(DEBUG) << "Launch end";
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
