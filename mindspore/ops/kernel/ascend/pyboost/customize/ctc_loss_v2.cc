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
#include <tuple>
#include "kernel/ascend/pyboost/customize/ctc_loss_v2.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
void ConvertIndexToInt64(const BaseTensorPtr &index, std::vector<int64_t> &index_vector) {
  index->data_sync();
  TypeId tensor_type_id = static_cast<TypeId>(index->data_type_c());
  size_t elem_num = index->DataSize();

  if (tensor_type_id == TypeId::kNumberTypeInt64) {
    int64_t *elem_ptr = static_cast<int64_t *>(index->data_c());
    for (size_t i = 0; i < elem_num; i++) {
      index_vector.push_back(elem_ptr[i]);
    }
  } else if (tensor_type_id == TypeId::kNumberTypeInt32) {
    int32_t *elem_ptr = static_cast<int32_t *>(index->data_c());
    for (size_t i = 0; i < elem_num; i++) {
      index_vector.push_back(static_cast<int64_t>(elem_ptr[i]));
    }
  } else if (tensor_type_id == TypeId::kNumberTypeInt16) {
    int16_t *elem_ptr = static_cast<int16_t *>(index->data_c());
    for (size_t i = 0; i < elem_num; i++) {
      index_vector.push_back(static_cast<int64_t>(elem_ptr[i]));
    }
  } else if (tensor_type_id == TypeId::kNumberTypeInt8) {
    int8_t *elem_ptr = static_cast<int8_t *>(index->data_c());
    for (size_t i = 0; i < elem_num; i++) {
      index_vector.push_back(static_cast<int64_t>(elem_ptr[i]));
    }
  } else if (tensor_type_id == TypeId::kNumberTypeUInt8) {
    uint8_t *elem_ptr = static_cast<uint8_t *>(index->data_c());
    for (size_t i = 0; i < elem_num; i++) {
      index_vector.push_back(static_cast<int64_t>(elem_ptr[i]));
    }
  } else {
    MS_LOG(EXCEPTION) << "Unsupported data type for index conversion: " << tensor_type_id;
  }
}
}  // namespace

std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr> CTCLossV2AscendCustomize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &logProbs_tensor, const BaseTensorPtr &targets_tensor,
  const BaseTensorPtr &inputLengths_tensor, const BaseTensorPtr &targetlengths_tensor, const Int64ImmPtr &blank,
  const Int64ImmPtr &reduction, const BoolImmPtr &zeroInfinity) {
  OpRunner::InferOpOutput(op, logProbs_tensor, targets_tensor, inputLengths_tensor, targetlengths_tensor, blank,
                        reduction, zeroInfinity);

  auto blank_imm = GetValue<int64_t>(blank);
  auto reduction_imm = GetValue<int64_t>(reduction);
  auto zeroInfinity_imm = GetValue<bool>(zeroInfinity);
  std::vector<int64_t> inputLengths_vector;
  std::vector<int64_t> targetlengths_vector;
  ConvertIndexToInt64(inputLengths_tensor, inputLengths_vector);
  ConvertIndexToInt64(targetlengths_tensor, targetlengths_vector);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), logProbs_tensor, targets_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, logProbs_tensor, targets_tensor, inputLengths_vector,
                                                  targetlengths_vector, blank_imm, reduction_imm, zeroInfinity_imm]() {
      MS_LOG(DEBUG) << "Run device task "
                    << " end";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, logProbs_tensor, targets_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      MS_LOG(DEBUG) << "Run device task "
                    << " start";
      LAUNCH_ACLNN(aclnnCtcLoss, device_context, op->stream_id(), logProbs_tensor, targets_tensor, inputLengths_vector,
                   targetlengths_vector, blank_imm, zeroInfinity_imm, outputs[0], outputs[1]);
      MS_LOG(DEBUG) << "Run device task "
                    << " end";
    }));
  return std::make_tuple(op->output(0), op->output(1));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
