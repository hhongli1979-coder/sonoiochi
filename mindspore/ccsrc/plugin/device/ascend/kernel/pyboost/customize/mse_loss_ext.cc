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

#include "plugin/device/ascend/kernel/pyboost/customize/mse_loss_ext.h"
#include <memory>
#include <unordered_map>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "mindapi/base/types.h"
#include "kernel/pyboost/auto_generate/broadcast_to.h"
#include "mindspore/ccsrc/kernel/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {

void CalBroadCastShape(std::vector<int64_t> &broadcast_shape, const std::vector<int64_t> &x_shape,
                       const std::vector<int64_t> &y_shape) {
  if (x_shape == y_shape) {
    broadcast_shape = x_shape;
    return;
  }

  auto x_length = x_shape.size();
  auto y_length = y_shape.size();
  auto res = x_length > y_length;
  size_t max_len = res ? x_length : y_length;
  size_t min_len = res ? y_length : x_length;
  const std::vector<int64_t> &max_shape = res ? x_shape : y_shape;
  const std::vector<int64_t> &min_shape = res ? y_shape : x_shape;

  broadcast_shape = max_shape;
  auto miss = max_len - min_len;
  for (size_t i = 0; i < min_len; i++) {
    auto dst_i = miss + i;
    if (max_shape[dst_i] == 1) {
      broadcast_shape[dst_i] = min_shape[i];
    }
  }
  return;
}

}  // namespace

namespace pyboost {
tensor::BaseTensorPtr MSELossExtAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                                const BaseTensorPtr &target_tensor, const Int64ImmPtr &reduction) {
  MS_LOG(DEBUG) << "MSELossExt call start";
  OpRunner::InferOpOutput(op, input_tensor, target_tensor, reduction);

  auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));
  // transform reduction enum value to corresponding value
  auto reduction_value = ConvertReductionForAclnn(reduction_imm);

  std::vector<int64_t> expand_shape;
  const std::vector<int64_t> &input_shape = input_tensor->shape();
  const std::vector<int64_t> &target_shape = target_tensor->shape();
  if (reduction_imm == Reduction::NONE) {
    expand_shape = op->output_value_simple_info()->shape_vector_[kIndex0];
  } else {
    CalBroadCastShape(expand_shape, input_shape, target_shape);
  }

  const ValueTuplePtr &expand_shape_ptr = ShapeVectorToValueTuple(expand_shape);
  MS_EXCEPTION_IF_NULL(expand_shape_ptr);

  BaseTensorPtr input_tensor_bd = input_tensor;
  BaseTensorPtr target_tensor_bd = target_tensor;

  if (input_shape != expand_shape) {
    const auto &broadcast_to_op =
      CREATE_PYBOOST_OP(BroadcastTo, op->device_context()->device_context_key_.device_name_);
    input_tensor_bd = broadcast_to_op->Call(input_tensor, expand_shape_ptr);
  }
  if (target_shape != expand_shape) {
    const auto &broadcast_to_op =
      CREATE_PYBOOST_OP(BroadcastTo, op->device_context()->device_context_key_.device_name_);
    target_tensor_bd = broadcast_to_op->Call(target_tensor, expand_shape_ptr);
  }

  // No need to convert input
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor_bd, target_tensor_bd);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor_bd, target_tensor_bd, reduction_value]() {
      MS_LOG(DEBUG) << "Run device task MSELossExt start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, input_tensor_bd, target_tensor_bd);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      LAUNCH_ACLNN(aclnnMseLoss, device_context, op->stream_id(), input_tensor_bd, target_tensor_bd, reduction_value,
                   outputs[0]);
      MS_LOG(DEBUG) << "Run device task MSELossExt end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
