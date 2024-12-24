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

#include "kernel/gpu/pyboost/customize/pow_tensor_scalar.h"
#include "kernel/gpu/pyboost/auto_generate/pow.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "kernel/gpu/pyboost/pyboost_gpu_custom_kernel_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr PowTensorScalarGPU::Call(const mindspore::tensor::BaseTensorPtr &input_tensor, const mindspore::ScalarPtr &exponent) {
    ProfileTrackerTask();
    PowTensorScalarGPU::Customize(get_op(), input_tensor, exponent);
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync && !device_context_->device_res_manager_->SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name();
    }
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(input_tensor, exponent);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(GPU, PowTensorScalar);
MS_REG_PYBOOST_GPU_CUSTOM_KERNEL(PowTensorScalar);
void PowTensorScalarGPU::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                   const ScalarPtr &exponent) {
  MS_LOG(DEBUG) << "PowTensorScalar Call start";
  OpRunner::InferOpOutput(op, input_tensor, exponent);

  const auto device_context = op->device_context();
  const auto &device_name = device_context->device_context_key_.device_name_;

  // the PowTensorScalar primitive does not support GPU, so use Pow instead.
  const auto pow_op = CREATE_PYBOOST_OP(Pow, device_name);

  // handle type promotion manually since the GPU kernelmod Pow does not support it
  const auto out_dtype = op->output(0)->Dtype();
  auto input_tensor_cast = input_tensor;
  if (input_tensor->Dtype()->type_id() != out_dtype->type_id()) {
    input_tensor_cast = PyBoostUtils::CastTensor(input_tensor, out_dtype->type_id(), device_name);
  }
  const auto exponent_tensor = PyBoostUtils::ScalarToTensor(exponent, out_dtype);

  const auto pow_out = pow_op->Call(input_tensor_cast, exponent_tensor);
  op->set_outputs({pow_out});

  MS_LOG(DEBUG) << "PowTensorScalar Call end";
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
