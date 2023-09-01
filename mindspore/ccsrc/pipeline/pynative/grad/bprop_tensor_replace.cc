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

#include "pipeline/pynative/grad/bprop_tensor_replace.h"
#include "pipeline/pynative/pynative_utils.h"
#include "include/backend/device_address.h"

namespace mindspore {
namespace pynative {
namespace {
void SaveForwardTensorForReplace(const ValuePtr &value, const TensorIdWithOpInfo &id_with_op_info,
                                 bool need_save_tensor_info, OpInfoWithTensorObject *op_info_with_tensor_object) {
  MS_EXCEPTION_IF_NULL(value);
  if (value->isa<tensor::Tensor>()) {
    auto tensor = value->cast<tensor::TensorPtr>();
    const auto it = id_with_op_info.find(tensor->id());
    if (it != id_with_op_info.end() && tensor->device_address() != nullptr) {
      // For release memory
      tensor->set_is_forward_output(true);
      if (!need_save_tensor_info) {
        return;
      }
      MS_EXCEPTION_IF_NULL(op_info_with_tensor_object);
      (void)(*op_info_with_tensor_object)[it->second.first].emplace_back(std::make_pair(it->second.second, tensor));
      MS_LOG(DEBUG) << "Save forward tensor " << tensor.get() << " id " << tensor->id()
                    << " device address: " << tensor->device_address() << " shape and dtype "
                    << tensor->GetShapeAndDataTypeInfo();
    }
  } else if (value->isa<ValueSequence>()) {
    const auto &value_seq = value->cast<ValueSequencePtr>();
    for (const auto &v : value_seq->value()) {
      SaveForwardTensorForReplace(v, id_with_op_info, need_save_tensor_info, op_info_with_tensor_object);
    }
  }
}

tensor::TensorPtr GetTensorFromOutValue(size_t index, const ValuePtr &v) {
  MS_EXCEPTION_IF_NULL(v);
  // Only one outpout
  if (index == kIndex0) {
    return v->cast<tensor::TensorPtr>();
  }
  // Multi output
  const auto &v_seq = v->cast<ValueSequencePtr>();
  MS_EXCEPTION_IF_NULL(v_seq);
  if (v_seq->size() < index) {
    MS_LOG(EXCEPTION) << "Get wrong index " << index << " with multi output size " << v_seq->size();
  }
  return v_seq->value()[index - kIndex1]->cast<tensor::TensorPtr>();
}
}  // namespace

void SetIdWithOpInfo(const ValuePtr &v, const std::string &op_info, size_t out_index,
                     TensorIdWithOpInfo *id_with_op_info) {
  MS_EXCEPTION_IF_NULL(v);
  MS_EXCEPTION_IF_NULL(id_with_op_info);
  if (v->isa<tensor::Tensor>()) {
    // Only one output, index will be 0
    const auto t = v->cast<tensor::TensorPtr>();
    (*id_with_op_info)[t->id()] = std::make_pair(op_info, out_index);
  } else if (v->isa<ValueSequence>()) {
    const auto &v_seq = v->cast<ValueSequencePtr>();
    // Multi output, index will increase from 1
    for (const auto &item : v_seq->value()) {
      SetIdWithOpInfo(item, op_info, ++out_index, id_with_op_info);
    }
  }
}

void UpdateForwardOutputTensorInfo(const std::string &op_info, const ValuePtr &v,
                                   const TensorReplaceInfo &replace_info) {
  const auto it = replace_info.op_info_with_tensor_object.find(op_info);
  if (it == replace_info.op_info_with_tensor_object.end()) {
    return;
  }
  for (const auto &elem : it->second) {
    const auto &new_tensor = GetTensorFromOutValue(elem.first, v);
    MS_EXCEPTION_IF_NULL(new_tensor);
    PyNativeAlgo::Common::GetPyNativeExecutor()->forward_executor()->RunContiguousTaskForTensor(new_tensor);
    PyNativeAlgo::Common::UpdatePreTensorInfo(new_tensor, elem.second);
  }
}

void SaveForwardOutputTensorInfo(const FuncGraphPtr &func_graph, bool need_save_tensor_info,
                                 TensorReplaceInfo *replace_info) {
  // Get all tensors obj in value node of bprop graph
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(replace_info);
  const auto &value_node_list = func_graph->value_nodes();
  for (const auto &elem : value_node_list) {
    auto value_node = elem.first->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(value_node);
    SaveForwardTensorForReplace(value_node->value(), replace_info->id_with_op_info, need_save_tensor_info,
                                &(replace_info->op_info_with_tensor_object));
  }
}
}  // namespace pynative
}  // namespace mindspore
