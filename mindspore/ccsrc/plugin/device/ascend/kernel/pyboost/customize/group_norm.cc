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

#include "plugin/device/ascend/kernel/pyboost/customize/group_norm.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "kernel/pyboost/auto_generate/contiguous.h"
#include "kernel/pyboost/auto_generate/reshape.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void GroupNormAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor,
                              const Int64ImmPtr &num_groups, const std::optional<TensorPtr> &gamma_opt_tensor,
                              const std::optional<TensorPtr> &beta_opt_tensor, const FP32ImmPtr &eps) {
  MS_LOG(DEBUG) << "Call start";
  // Convert ValuePtr to c++ scalar
  OpRunner::InferOpOutput(op, input_tensor, num_groups, gamma_opt_tensor, beta_opt_tensor, eps);
  auto num_groups_imm = GetValue<int64_t>(num_groups);
  auto eps_imm = static_cast<double>(GetValue<float>(eps));

  TensorPtr X_tensor;
  if (!input_tensor->storage_info()->is_contiguous) {
    auto contiguous_op = CREATE_PYBOOST_OP(Contiguous, kAscendDevice);
    contiguous_op->set_primitive(prim::kPrimContiguous);
    X_tensor = contiguous_op->Call(input_tensor);
  } else {
    X_tensor = input_tensor;
  }
  const auto &shape = input_tensor->shape();
  const int64_t N = shape[0];
  const int64_t C = shape[1];
  const int64_t HxW = std::accumulate(shape.begin() + 2, shape.end(), 1, std::multiplies<int64_t>());
  runtime::DeviceAddressUtils::CreateInputAddress(op->device_context(), X_tensor, "X_tensor");
  runtime::DeviceAddressUtils::CreateInputAddress(op->device_context(), gamma_opt_tensor, "gamma_opt_tensor");
  runtime::DeviceAddressUtils::CreateInputAddress(op->device_context(), beta_opt_tensor, "beta_opt_tensor");
  PrepareOpOutputs(op->device_context(), op->outputs());
  // Async
  DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>(
    [op, X_tensor, gamma_opt_tensor, beta_opt_tensor, N, C, HxW, num_groups_imm, eps_imm]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      runtime::DeviceAddressUtils::MallocForInput(device_context, X_tensor, "X_tensor");
      runtime::DeviceAddressUtils::MallocForInput(device_context, gamma_opt_tensor, "gamma_opt_tensor");
      runtime::DeviceAddressUtils::MallocForInput(device_context, beta_opt_tensor, "beta_opt_tensor");
      // Malloc for output tensors
      MallocOpOutputs(device_context, outputs);
      auto stream_ptr = device::ascend::AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
      LAUNCH_ACLNN(aclnnGroupNorm, device_context, stream_ptr, X_tensor, gamma_opt_tensor, beta_opt_tensor, N, C, HxW,
                   num_groups_imm, eps_imm, outputs[0], outputs[1], outputs[2]);
      MS_LOG(DEBUG) << "Launch end";
    }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
