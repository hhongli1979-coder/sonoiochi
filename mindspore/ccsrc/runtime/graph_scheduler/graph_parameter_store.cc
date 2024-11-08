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
#include "include/backend/device_address.h"

namespace mindspore {
namespace runtime {
void GraphParameterStore::ResetPrepareState() {
  for (size_t i = 0; i < parameter_device_tensors_.size(); ++i) {
    auto &device_tensors = parameter_device_tensors_[i];
    device_tensors.second = false;
  }
}

void GraphParameterStore::ResetAddrRefCount(size_t index, DeviceTensorType value_type) {
  if (index >= parameter_device_tensors_.size() || parameter_device_tensors_.size() != user_cnts_.size()) {
    MS_LOG(EXCEPTION) << "Fetch parameter position is larger than the size of parameter device tensors.";
  }
  auto &user_cnt = user_cnts_[index];
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  const auto &device_tensors = parameter_device_tensors_[index].first;
  for (size_t i = 0; i < device_tensors.size(); ++i) {
    MS_EXCEPTION_IF_NULL(device_tensors[i]);
    if (device_tensors[i]->GetDeviceType() == value_type) {
      device_tensors[i]->set_original_ref_count(user_cnt[i]);
      device_tensors[i]->ResetRefCount();
      return;
    }
  }
}

DeviceTensorPtr GraphParameterStore::FetchInput(size_t index, DeviceTensorType value_type) const {
  if (index >= parameter_device_tensors_.size()) {
    MS_LOG(EXCEPTION) << "Fetch parameter position is larger than the size of parameter device tensors.";
  }
  std::shared_lock<std::shared_mutex> lock(param_mutex_);
  const auto &device_tensors = parameter_device_tensors_[index].first;
  for (const auto &device_tensor : device_tensors) {
    MS_EXCEPTION_IF_NULL(device_tensor);
    if (device_tensor->GetDeviceType() == value_type) {
      return device_tensor;
    }
  }
  return nullptr;
}

std::vector<DeviceTensorPtr> GraphParameterStore::FetchInput(size_t index) const {
  if (index >= parameter_device_tensors_.size()) {
    MS_LOG(EXCEPTION) << "Fetch parameter position is larger than the size of parameter device tensors.";
  }
  std::shared_lock<std::shared_mutex> lock(param_mutex_);
  return parameter_device_tensors_[index].first;
}

void GraphParameterStore::RefreshInput(size_t index, const std::vector<DeviceTensorPtr> &values,
                                       const std::vector<size_t> &user_cnt) {
  if (index >= parameter_device_tensors_.size()) {
    MS_LOG(EXCEPTION) << "Refresh parameter position is larger than the size of parameter device tensors.";
  }
  if (values.size() != user_cnt.size()) {
    MS_LOG(EXCEPTION) << "Refresh parameter and user cnt size are not same, the device tensor size: " << values.size()
                      << ", user cnt size: " << user_cnt;
  }
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  parameter_device_tensors_[index].first = values;
  user_cnts_[index] = user_cnt;
}

void GraphParameterStore::Push(const std::vector<DeviceTensorPtr> &values) {
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  parameter_device_tensors_.emplace_back(values, false);
  user_cnts_.emplace_back(std::vector<size_t>(values.size(), 0));
}

void GraphParameterStore::Push(size_t index, const DeviceTensorPtr &value, DeviceTensorType value_type, size_t cnt) {
  if (index >= parameter_device_tensors_.size()) {
    MS_LOG(EXCEPTION) << "Refresh parameter position is larger than the size of parameter device tensors.";
  }
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  auto &device_tensors = parameter_device_tensors_[index].first;
  auto &user_cnt = user_cnts_[index];
  for (size_t i = 0; i < device_tensors.size(); ++i) {
    if (device_tensors[i] == nullptr || device_tensors[i]->GetDeviceType() == value_type) {
      device_tensors[i] = value;
      user_cnt[i] = cnt;
      return;
    }
  }
  parameter_device_tensors_[index].first.emplace_back(value);
  user_cnts_[index].emplace_back(cnt);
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
    auto &device_tensors = parameter_device_tensors_[index].first;
    for (size_t i = 0; i < device_tensors.size(); ++i) {
      if (device_tensors[i] == nullptr) {
        continue;
      }
      if (device_tensors[i]->original_ref_count() == SIZE_MAX && !device_tensors[i]->is_ptr_persisted()) {
        parameter_device_tensors_[index].first.at(i) = nullptr;
      }
    }
  }
}
}  // namespace runtime
}  // namespace mindspore
