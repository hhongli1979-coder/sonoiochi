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

#include "kernel/ascend/pyboost/customize/count_nonzero.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

tensor::BaseTensorPtr CountNonZeroAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                  const BaseTensorPtr &input_tensor,
                                                  const std::optional<ValueTuplePtr> &dims) {
  ScalarPtr other;
  TypeId other_type = input_tensor->data_type();
  if (other_type == kNumberTypeComplex || other_type == kNumberTypeComplex64 || other_type == kNumberTypeComplex128) {
    MAKE_SCALAR(0, kNumberTypeInt8, other);
  } else {
    MAKE_SCALAR(0, other_type, other);
  }
  BoolImmPtr keep_dims = std::make_shared<BoolImm>(false);
  const auto keep_dims_imm = GetValue<bool>(keep_dims);
  std::vector<int64_t> dims_vector{};
  TypeId out_dtype = kNumberTypeInt64;
  OpRunner::InferOpOutput(op, input_tensor, dims);

  if (dims.has_value()) {
    dims_vector = ConvertValueTupleToVector<int64_t>(dims.value());
  }

  auto ne_tensor = std::make_shared<BaseTensor>(kNumberTypeBool, input_tensor->shape());
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor, ne_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());
  // Async

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, input_tensor, other, dims_vector, keep_dims_imm, out_dtype, ne_tensor]() {
      auto device_context = op->device_context();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(op->device_context(), input_tensor, ne_tensor);
      // Malloc for output tensors
      const auto &outputs = op->outputs();
      PyBoostUtils::MallocOpOutputs(op->device_context(), outputs);
      LAUNCH_ACLNN(aclnnNeScalar, device_context, op->stream_id(), input_tensor, other, ne_tensor);
      LAUNCH_ACLNN(aclnnReduceSum, device_context, op->stream_id(), ne_tensor, dims_vector, keep_dims_imm, out_dtype,
                   outputs[0]);
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
