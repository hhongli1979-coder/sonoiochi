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

#include "kernel/gpu/pyboost/customize/pow_scalar_tensor.h"
#include "kernel/gpu/pyboost/auto_generate/pow.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "kernel/gpu/pyboost/pyboost_gpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr PowScalarTensorGPU::Call(const mindspore::ScalarPtr &input, const mindspore::tensor::BaseTensorPtr &exponent_tensor) {
    ProfileTrackerTask();
    PowScalarTensorGPU::Customize(get_op(), input, exponent_tensor);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context_->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(input, exponent_tensor);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(GPU, PowScalarTensor);
MS_REG_PYBOOST_GPU_CUSTOM_KERNEL(PowScalarTensor);
void PowScalarTensorGPU::Customize(const std::shared_ptr<OpRunner> &op, const ScalarPtr &input,
                                   const BaseTensorPtr &exponent_tensor) {
  MS_LOG(DEBUG) << "PowScalarTensor Call start";
  OpRunner::InferOpOutput(op, input, exponent_tensor);

  const auto device_context = op->device_context();
  const auto &device_name = device_context->device_context_key_.device_name_;

  // the PowScalarTensor primitive does not support GPU, so use Pow instead.
  const auto pow_op = CREATE_PYBOOST_OP(Pow, device_name);

  // handle type promotion manually since the GPU kernelmod Pow does not support it
  const auto out_dtype = op->output(0)->Dtype();
  auto exp_tensor_cast = exponent_tensor;
  if (exponent_tensor->Dtype()->type_id() != out_dtype->type_id()) {
    exp_tensor_cast = PyBoostUtils::CastTensor(exponent_tensor, out_dtype->type_id(), device_name);
  }
  const auto input_tensor = PyBoostUtils::ScalarToTensor(input, out_dtype);

  const auto pow_out = pow_op->Call(input_tensor, exp_tensor_cast);
  op->set_outputs({pow_out});

  MS_LOG(DEBUG) << "PowScalarTensor Call end";
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
