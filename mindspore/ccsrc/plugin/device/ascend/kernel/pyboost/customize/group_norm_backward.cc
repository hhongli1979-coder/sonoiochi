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

namespace mindspore {
namespace kernel {
namespace pyboost {
void GroupNormBackwardAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &dout_tensor, const TensorPtr &input_tensor,
                                    const TensorPtr &mean_tensor, const TensorPtr &rstd_tensor, const TensorPtr &weight_opt_tensor, 
                                    const Int64ImmPtr &N, const Int64ImmPtr &C, const Int64ImmPtr &HxW, const Int64ImmPtr &num_groups,
                                    const ValueTuplePtr &output_mask) {
  MS_LOG(DEBUG) << "Call start";
  // Convert ValuePtr to c++ scalar
  OpRunner::InferOpOutput(op, dout_tensor, input_tensor, mean_tensor, rstd_tensor, weight_opt_tensor, N, C, HxW, num_groups, output_mask);

  TensorPtr X_tensor;

  auto contiguous_op = CREATE_PYBOOST_OP(Contiguous, kAscendDevice);
  contiguous_op->set_primitive(prim::kPrimContiguous);
  X_tensor = contiguous_op->Call(input_tensor);

  auto N_imm = GetValue<int64_t>(N);
  auto C_imm = GetValue<int64_t>(C);
  auto HxW_imm = GetValue<int64_t>(HxW);
  auto num_groups_imm = GetValue<int64_t>(num_groups);
  std::vector<int64_t> mask = ConvertValueTupleToVector<int64_t>(output_mask);

  std::vector<uint8_t> output_mask_vector;
  for (size_t i = 0; i < mask.size(); i++) {
    output_mask_vector[i] = static_cast<uint8_t>(mask[i]);
  }

  PyBoostUtils::PrepareOpInputs(op->device_context(), dout_tensor, X_tensor, mean_tensor, rstd_tensor, weight_opt_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->outputs());
  // Async
  PyBoostUtils::DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>(
    [op, dout_tensor, X_tensor, mean_tensor, rstd_tensor, weight_opt_tensor, N_imm, C_imm, HxW_imm, num_groups_imm, output_mask_vector]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      runtime::DeviceAddressUtils::MallocForInput(device_context, dout_tensor);
      runtime::DeviceAddressUtils::MallocForInput(device_context, X_tensor);
      runtime::DeviceAddressUtils::MallocForInput(device_context, mean_tensor);
      runtime::DeviceAddressUtils::MallocForInput(device_context, rstd_tensor);
      runtime::DeviceAddressUtils::MallocForInput(device_context, weight_opt_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      auto stream_ptr = device::ascend::AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
      LAUNCH_ACLNN(aclnnGroupNormBackward, device_context, stream_ptr, dout_tensor, X_tensor, mean_tensor, rstd_tensor,
                   weight_opt_tensor, N_imm, C_imm, HxW_imm, num_groups_imm, output_mask_vector, outputs[0], outputs[1], outputs[2]);
      MS_LOG(DEBUG) << "Launch end";
    }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
