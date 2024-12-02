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

#include "kernel/ascend/pyboost/customize/grouped_matmul.h"
#include <memory>
#include <functional>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "kernel/ascend/pyboost/auto_generate/transpose.h"
#include "kernel/common/pyboost/op_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
std::vector<BaseTensorPtr> ConvertOptiaonlValueTupleToVector(const std::optional<ValueTuplePtr> &tensor_list_opt) {
  if (tensor_list_opt.has_value()) {
    return ConvertValueTupleToVector<BaseTensorPtr>(tensor_list_opt.value());
  }
  return {};
}

ValueTuplePtr GetTransposePerm(const BaseTensorPtr &weight_tensor) {
  const auto &shape = weight_tensor->shape();
  size_t size = shape.size();
  std::vector<ValuePtr> perm(size);
  if (size < kDim2) {
    auto zero = std::make_shared<Int64Imm>(0);
    perm[0] = MakeValue(zero);
    return std::make_shared<ValueTuple>(perm);
  }
  perm[size - kDim1] = MakeValue(static_cast<int64_t>(size - kDim2));
  perm[size - kDim2] = MakeValue(static_cast<int64_t>(size - kDim1));
  for (size_t i = 0; i < size - kDim2; ++i) {
    perm[i] = MakeValue(static_cast<int64_t>(i));
  }
  return std::make_shared<ValueTuple>(perm);
}
}  // namespace
void GroupedMatmulAscendCustomize(const std::shared_ptr<OpRunner> &op, const ValueTuplePtr &x_tensor_list,
                                  const ValueTuplePtr &weight_tensor_list,
                                  const std::optional<ValueTuplePtr> &bias_tensor_list,
                                  const std::optional<ValueTuplePtr> &scale_tensor_list,
                                  const std::optional<ValueTuplePtr> &offset_tensor_list,
                                  const std::optional<ValueTuplePtr> &antiquant_scale_tensor_list,
                                  const std::optional<ValueTuplePtr> &antiquant_offset_tensor_list,
                                  const std::optional<BaseTensorPtr> &group_list_tensor, const Int64ImmPtr &split_item,
                                  const Int64ImmPtr &group_type, const BoolImmPtr &transpose_x,
                                  const BoolImmPtr &transpose_weight) {
  MS_LOG(DEBUG) << "Call GroupedMatmul start";
  // Convert ValuePtr to c++ scalar
  OpRunner::InferOpOutput(op, x_tensor_list, weight_tensor_list, bias_tensor_list, scale_tensor_list,
                          offset_tensor_list, antiquant_scale_tensor_list, antiquant_offset_tensor_list,
                          group_list_tensor, split_item, group_type, transpose_x, transpose_weight);

  std::vector<BaseTensorPtr> x_tensor_list_vector = ConvertValueTupleToVector<BaseTensorPtr>(x_tensor_list);
  std::vector<BaseTensorPtr> weight_tensor_list_vector = ConvertValueTupleToVector<BaseTensorPtr>(weight_tensor_list);
  std::vector<BaseTensorPtr> bias_tensor_list_vector = ConvertOptiaonlValueTupleToVector(bias_tensor_list);
  std::vector<BaseTensorPtr> scale_tensor_list_vector = ConvertOptiaonlValueTupleToVector(scale_tensor_list);
  std::vector<BaseTensorPtr> offset_tensor_list_vector = ConvertOptiaonlValueTupleToVector(offset_tensor_list);
  std::vector<BaseTensorPtr> antiquant_scale_tensor_list_vector =
    ConvertOptiaonlValueTupleToVector(antiquant_scale_tensor_list);
  std::vector<BaseTensorPtr> antiquant_offset_tensor_list_vector =
    ConvertOptiaonlValueTupleToVector(antiquant_offset_tensor_list);

  auto split_item_imm = GetValue<int64_t>(split_item);
  auto group_type_imm = GetValue<int64_t>(group_type);
  auto transpose_x_imm = GetValue<bool>(transpose_x);
  auto transpose_weight_imm = GetValue<bool>(transpose_weight);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x_tensor_list_vector, weight_tensor_list_vector,
                                bias_tensor_list_vector, scale_tensor_list_vector, offset_tensor_list_vector,
                                antiquant_scale_tensor_list_vector, antiquant_offset_tensor_list_vector,
                                group_list_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  auto device_context = op->device_context();
  const auto &device_name = device_context->device_context_key_.device_name_;
  if (transpose_x_imm) {
    size_t x_size = x_tensor_list_vector.size();
    for (size_t i = 0; i < x_size; ++i) {
      auto transpose_op = CREATE_PYBOOST_OP(Transpose, device_name);
      auto ori_x_tensor = x_tensor_list_vector[i];
      x_tensor_list_vector[i] = transpose_op->Call(ori_x_tensor, GetTransposePerm(ori_x_tensor));
    }
  }
  if (transpose_weight_imm) {
    size_t weight_size = weight_tensor_list_vector.size();
    for (size_t i = 0; i < weight_size; ++i) {
      auto transpose_op = CREATE_PYBOOST_OP(Transpose, device_name);
      auto ori_w_tensor = weight_tensor_list_vector[i];
      weight_tensor_list_vector[i] = transpose_op->Call(ori_w_tensor, GetTransposePerm(ori_w_tensor));
    }
  }
  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, x_tensor_list_vector, weight_tensor_list_vector, bias_tensor_list_vector, scale_tensor_list_vector,
     offset_tensor_list_vector, antiquant_scale_tensor_list_vector, antiquant_offset_tensor_list_vector,
     group_list_tensor, split_item_imm, group_type_imm]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, x_tensor_list_vector, weight_tensor_list_vector,
                                   bias_tensor_list_vector, scale_tensor_list_vector, offset_tensor_list_vector,
                                   antiquant_scale_tensor_list_vector, antiquant_offset_tensor_list_vector,
                                   group_list_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      LAUNCH_ACLNN(aclnnGroupedMatmulV3, device_context, op->stream_id(), x_tensor_list_vector,
                   weight_tensor_list_vector, bias_tensor_list_vector, scale_tensor_list_vector,
                   offset_tensor_list_vector, antiquant_scale_tensor_list_vector, antiquant_offset_tensor_list_vector,
                   group_list_tensor, split_item_imm, group_type_imm, outputs);
      MS_LOG(DEBUG) << "Launch GroupedMatmul end";
    }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
