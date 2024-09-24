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

#include "kernel/ascend/pyboost/customize/t_ext.h"
#include <memory>
#include <vector>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/op_register.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "kernel/ascend/pyboost/auto_generate/transpose.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void TExtAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor) {
  MS_LOG(DEBUG) << "TExt Launch start";
  OpRunner::InferOpOutput(op, input_tensor);
  auto device_context = op->device_context();
  auto input_rank = input_tensor->shape().size();

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  if(input_rank == kDim2){
    const auto &device_name = device_context->device_context_key_.device_name_;
    auto transpose_op = CREATE_PYBOOST_OP(Transpose, device_name);
    std::vector<ValuePtr> perm(input_rank);
    perm[1] = MakeValue(static_cast<int64_t>(0));
    perm[0] = MakeValue(static_cast<int64_t>(1));
    auto output_tensor = transpose_op->Call(input_tensor, std::make_shared<ValueTuple>(perm));
    op->set_outputs({output_tensor});
  }
  else{
    auto output_tensor = input_tensor;
    op->set_outputs({output_tensor});
  }
  MS_LOG(DEBUG) << "TExt Launch end";
  return;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
