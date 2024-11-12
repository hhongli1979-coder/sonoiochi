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
#include "runtime/graph_scheduler/graph_parameter_store.h"
#include "runtime/graph_scheduler/actor/actor_common.h"
#include "utils/ms_context.h"
#include "utils/llm_manager.h"

namespace mindspore {
namespace runtime {
void GraphParameterStore::ResetPrepareState() {
  for (size_t i = 0; i < parameter_device_tensors_.size(); ++i) {
    auto &device_tensors = parameter_device_tensors_[i];
    for (size_t j = 0; j < device_tensors.size(); ++j) {
      device_tensors[j].second.second = false;
    }
  }
}

void GraphParameterStore::ResetAddrRefCount(size_t outer_index, size_t inner_index, DeviceTensorType value_type) {
  CheckIndexValid(outer_index, inner_index);
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  auto &device_tensor_with_info = parameter_device_tensors_[outer_index][inner_index];
  auto &device_tensor = device_tensor_with_info.first;
  if (device_tensor != nullptr && device_tensor->GetDeviceType() == value_type) {
    auto user_cnt = device_tensor_with_info.second.first;
    device_tensor->set_original_ref_count(user_cnt);
    device_tensor->ResetRefCount();
    return;
  }

  auto &heter_device_tensor_with_info = heter_device_tensors_[outer_index][inner_index];
  auto &heter_device_tensor = heter_device_tensor_with_info.first;
  if (heter_device_tensor != nullptr && heter_device_tensor->GetDeviceType() == value_type) {
    auto user_cnt = heter_device_tensor_with_info.second;
    heter_device_tensor->set_original_ref_count(user_cnt);
    heter_device_tensor->ResetRefCount();
  }
}

DeviceTensorPtr GraphParameterStore::Fetch(size_t outer_index, size_t inner_index, DeviceTensorType value_type) {
  CheckIndexValid(outer_index, inner_index);
  std::shared_lock<std::shared_mutex> lock(param_mutex_);
  const auto &device_tensor_with_info = parameter_device_tensors_[outer_index][inner_index];
  const auto &device_tensor = device_tensor_with_info.first;
  if (device_tensor != nullptr && device_tensor->GetDeviceType() == value_type) {
    return device_tensor;
  }

  const auto &heter_device_tensor_with_info = heter_device_tensors_[outer_index][inner_index];
  const auto &heter_device_tensor = heter_device_tensor_with_info.first;
  if (heter_device_tensor != nullptr && heter_device_tensor->GetDeviceType() == value_type) {
    return heter_device_tensor;
  }
  return nullptr;
}

std::vector<DeviceTensorPtr> GraphParameterStore::Fetch(size_t outer_index, size_t inner_index) {
  CheckIndexValid(outer_index, inner_index);
  std::shared_lock<std::shared_mutex> lock(param_mutex_);
  std::vector<DeviceTensorPtr> input_list;
  const auto &device_tensor_with_info = parameter_device_tensors_[outer_index][inner_index];
  const auto &device_tensor = device_tensor_with_info.first;
  if (device_tensor != nullptr) {
    input_list.push_back(device_tensor);
  }

  const auto &heter_device_tensor_with_info = heter_device_tensors_[outer_index][inner_index];
  const auto &heter_device_tensor = heter_device_tensor_with_info.first;
  if (heter_device_tensor != nullptr) {
    input_list.push_back(heter_device_tensor);
  }
  return input_list;
}

void GraphParameterStore::Push(size_t outer_index, size_t inner_index, const DeviceTensorPtr &value,
                               DeviceTensorType value_type, size_t cnt) {
  auto is_heter = CheckDeviceTensorHeter(outer_index, inner_index, value_type);
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  if (!is_heter) {
    auto &device_tensor_with_info = parameter_device_tensors_[outer_index][inner_index];
    device_tensor_with_info.first = value;
    device_tensor_with_info.second.first = cnt;
  }

  auto &heter_device_tensor_with_info = heter_device_tensors_[outer_index][inner_index];
  heter_device_tensor_with_info.first = value;
  heter_device_tensor_with_info.second = cnt;
}

TensorPtr GraphParameterStore::FetchTensor(size_t args_index, const KernelWithIndex &node) const {
  const auto &tensor = FetchInputTensorByArg(*input_args_, args_index, node);
  static const bool enable_infer_boost = MsContext::GetInstance()->IsEnableInferBoost();
  if (enable_infer_boost && EnableKbkSubGraphExecute()) {
    auto &llm_manager = LLMManager::GetInstance();
    llm_manager.add_graph_input(node.first->fullname_with_scope(), tensor->data_ptr());
  }
  return tensor;
}

void GraphParameterStore::ReleaseNonWeightInput() {
  for (auto index : non_weight_ref_max_inputs_) {
    CheckIndexValid(index.first, index.second);
    auto &device_tensor_with_info = parameter_device_tensors_[index.first][index.second];
    auto &device_tensor = device_tensor_with_info.first;
    if (device_tensor != nullptr && device_tensor->original_ref_count() == SIZE_MAX &&
        !device_tensor->is_ptr_persisted()) {
      device_tensor_with_info.first = nullptr;
    }

    auto &heter_device_tensor_with_info = heter_device_tensors_[index.first][index.second];
    auto &heter_device_tensor = heter_device_tensor_with_info.first;
    if (heter_device_tensor != nullptr && heter_device_tensor->original_ref_count() == SIZE_MAX &&
        !heter_device_tensor->is_ptr_persisted()) {
      device_tensor_with_info.first = nullptr;
    }
  }
}

void GraphParameterStore::SupplyDeviceTensors(std::vector<DeviceTensorPtr> &device_tensors) {
  for (size_t i = 0; i < param_weight_idx_map.size(); ++i) {
    size_t outer_idx = param_weight_idx_map[i].first;
    size_t inner_idx = param_weight_idx_map[i].second;
    if (parameter_device_tensors_[outer_idx][inner_idx].first != nullptr) {
      device_tensors.push_back(parameter_device_tensors_[outer_idx][inner_idx].first);
    }
    if (heter_device_tensors_[outer_idx][inner_idx].first != nullptr) {
      device_tensors.push_back(heter_device_tensors_[outer_idx][inner_idx].first);
    }
  }
}

void GraphParameterStore::Push(size_t outer_index, size_t inner_index) {
  param_weight_idx_map.push_back(std::make_pair(outer_index, inner_index));
}

bool GraphParameterStore::HasDeviceAddress(size_t outer_index, size_t inner_index) {
  if (parameter_device_tensors_[outer_index][inner_index].first == nullptr) {
    return false;
  }
  return true;
}

}  // namespace runtime
}  // namespace mindspore
