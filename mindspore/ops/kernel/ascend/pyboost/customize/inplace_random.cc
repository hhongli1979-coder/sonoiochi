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

#include "kernel/ascend/pyboost/customize/inplace_random.h"
#include "op_def/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
int64_t GetTypeLimit(TypeId type) {
  return 0;
}

tensor::BaseTensorPtr InplaceRandomAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                 const BaseTensorPtr &tensor_tensor, const Int64ImmPtr from,
                                                 const std::optional<Int64ImmPtr> &to, const BaseTensorPtr &seed,
                                                 const BaseTensorPtr &offset) {
  OpRunner::InferOpOutput(op, tensor_tensor, from, to, seed, offset);
  auto [seed_imm, offset_imm] = UpdateGeneratorState(seed, offset);
  auto from_imm = GetValueWithCheck<int64_t>(from);
  int64_t to_imm;
  if (to.has_value) {
    to_imm = GetValueWithCheck<int64_t>(to);
  } else {
    to_imm = GetTypeLimit(tensor_tensor->Dtype());
  }
  auto device_context = op->device_context();
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), tensor_tensor);
  op->set_outputs({tensor_tensor});

  // Async
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, tensor_tensor, seed_imm, offset_imm, from_imm, to_imm]() {
      auto device_context = op->device_context();
      LAUNCH_ACLNN(aclnnInplaceRandom, device_context, op->stream_id(), tensor_tensor, from_imm, to_imm, seed_imm,
                   offset_imm);
    }));
  return op->outputs(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
