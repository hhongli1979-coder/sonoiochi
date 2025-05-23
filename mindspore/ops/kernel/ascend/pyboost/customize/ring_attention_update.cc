/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/pyboost/customize/ring_attention_update.h"
#include <string>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "runtime/device/device_address_utils.h"
#include "plugin/res_manager/ascend/op_adapter/op_adapter_base.h"
#include "mindspore/ops/op_def/op_enum.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<int64_t> RAUConvertTensorToVector(const std::string &prim_name, const std::string &tensor_name,
                                              const std::optional<tensor::BaseTensorPtr> &tensor_opt) {
  if (!tensor_opt.has_value()) {
    return std::vector<int64_t>();
  }
  auto tensor = tensor_opt.value();
  tensor->data_sync();
  TypeId tensor_type_id = static_cast<TypeId>(tensor->data_type_c());
  if (tensor_type_id != TypeId::kNumberTypeInt64 && tensor_type_id != TypeId::kNumberTypeInt32) {
    MS_EXCEPTION(TypeError) << "For " << prim_name << ", the input " << tensor_name
                            << " for conversion to int array must be of type Int32 or Int64,"
                            << " but got " << TypeIdToString(tensor_type_id);
  }
  std::vector<int64_t> converted_sequence;
  size_t elem_num = tensor->DataSize();
  if (tensor_type_id == TypeId::kNumberTypeInt64) {
    int64_t *elem_ptr = static_cast<int64_t *>(tensor->data_c());
    for (size_t i = 0; i < elem_num; i++) {
      converted_sequence.push_back(elem_ptr[i]);
    }
  } else {
    int32_t *elem_ptr = static_cast<int32_t *>(tensor->data_c());
    for (size_t i = 0; i < elem_num; i++) {
      converted_sequence.push_back(elem_ptr[i]);
    }
  }
  MS_LOG(DEBUG) << "Convert tensor to vector " << converted_sequence;
  return converted_sequence;
}

bool CheckQlenList(const std::vector<int64_t> &seq_list, const ShapeVector &t_shape) {
  if (t_shape.empty()) {
    return false;
  }
  bool is_increased = true;
  auto num = seq_list.size();
  for (size_t i = 1; i < num; ++i) {
    if (seq_list[i] < seq_list[i - 1]) {
      is_increased = false;
      break;
    }
  }
  return is_increased && seq_list[num - 1] == t_shape[kIndex0] && seq_list[kIndex0] == 0;
}

std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr, tensor::BaseTensorPtr> RingAttentionUpdateAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &prev_attn_out, const BaseTensorPtr &prev_softmax_max,
  const BaseTensorPtr &prev_softmax_sum, const BaseTensorPtr &cur_attn_out, const BaseTensorPtr &cur_softmax_max,
  const BaseTensorPtr &cur_softmax_sum, const std::optional<BaseTensorPtr> &actual_seq_qlen, const Int64ImmPtr layout) {
  OpRunner::InferOpOutput(op, prev_attn_out, prev_softmax_max, prev_softmax_sum, cur_attn_out, cur_softmax_max,
                          cur_softmax_sum, actual_seq_qlen, layout);
  auto layout_str = mindspore::device::ascend::FASInputLayoutMode::ConvertEnumToString(GetValue<int64_t>(layout));
  if (layout_str != "SBH" && layout_str != "TND") {
    MS_EXCEPTION(ValueError) << "For RingAttentionUpdate, the value of 'layout' must be SBH/TND.";
  }
  if (layout_str == "TND" && !actual_seq_qlen.has_value()) {
    MS_LOG(EXCEPTION) << "For 'RingAttentionUpdate', 'actual_seq_qlen' cannot be None when layout is TND.";
  }
  BaseTensorPtr actual_seq_qlen_tensor;
  std::vector<int64_t> actual_seq_qlen_vector;
  actual_seq_qlen_vector = RAUConvertTensorToVector("RingAttentionUpdate", "actual_seq_qlen", actual_seq_qlen);
  if (actual_seq_qlen.has_value()) {
    actual_seq_qlen_tensor = actual_seq_qlen.value();
  } else if (!actual_seq_qlen.has_value() && layout_str == "SBH") {
    ScalarPtr placeholder = std::make_shared<Int64Imm>(0);
    actual_seq_qlen_tensor = ScalarToTensor(placeholder);
  }
  if (layout_str == "TND" && !CheckQlenList(actual_seq_qlen_vector, prev_attn_out->shape_c())) {
    MS_LOG(EXCEPTION) << "For 'RingAttentionUpdate', 'actual_seq_qlen' must be non-decreasing array starts with 0 and "
                         "the last number is equal to T.";
  }

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), prev_attn_out, prev_softmax_max,
                                prev_softmax_sum, cur_attn_out, cur_softmax_max, cur_softmax_sum,
                                actual_seq_qlen_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, prev_attn_out, prev_softmax_max, prev_softmax_sum, cur_attn_out, cur_softmax_max, cur_softmax_sum,
     actual_seq_qlen_tensor, layout_str]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, prev_attn_out, prev_softmax_max, prev_softmax_sum, cur_attn_out,
                                   cur_softmax_max, cur_softmax_sum, actual_seq_qlen_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      MS_LOG(DEBUG) << op->primitive()->name() << " Call start";
      LAUNCH_ACLNN(aclnnRingAttentionUpdate, device_context, op->stream_id(), prev_attn_out, prev_softmax_max,
                   prev_softmax_sum, cur_attn_out, cur_softmax_max, cur_softmax_sum, actual_seq_qlen_tensor, layout_str,
                   outputs[kIndex0], outputs[kIndex1], outputs[kIndex2]);
      MS_LOG(DEBUG) << op->primitive()->name() << " Launch end";
    }));
  return std::make_tuple(op->output(kIndex0), op->output(kIndex1), op->output(kIndex2));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
