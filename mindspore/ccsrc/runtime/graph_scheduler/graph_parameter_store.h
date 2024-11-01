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

#ifndef MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_GRAPH_PARAMETER_STORE_H_
#define MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_GRAPH_PARAMETER_STORE_H_

#include <memory>
#include <map>
#include <set>
#include <vector>
#include <utility>
#include <shared_mutex>
#include "utils/ms_utils.h"
#include "include/backend/visible.h"
#include "include/backend/device_address.h"

namespace mindspore {
namespace runtime {
using DeviceTensor = mindspore::device::DeviceAddress;
using DeviceTensorType = mindspore::device::DeviceType;
using DeviceTensorPtr = std::shared_ptr<DeviceTensor>;
using KernelWithIndex = std::pair<AnfNodePtr, size_t>;

// The device tensor mainly includes address ptr, size and reference count,
// which represents the basic data structure of kernel launch and transfers between actors.
// The args are input from the front every step.
// The parameter device tensors (such as weight and non-weight parameter) and the args are save in
// the store, so they can be known by actors and be used for preparing data in actor.
class BACKEND_EXPORT GraphParameterStore {
 public:
  GraphParameterStore() = default;
  ~GraphParameterStore() = default;

  void set_input_args(VectorRef *args) { input_args_ = args; }
  VectorRef *get_input_args() const { return input_args_; }

  void set_device_tensor_prepared(size_t index, bool is_prepared) {
    if (index >= parameter_device_tensors_.size()) {
      MS_LOG(EXCEPTION) << "Set parameter position is larger than the size of parameter device tensors.";
    }
    parameter_device_tensors_[index].second = is_prepared;
  }
  bool get_device_tensor_prepared(size_t index) {
    if (index >= parameter_device_tensors_.size()) {
      MS_LOG(EXCEPTION) << "Get parameter position is larger than the size of parameter device tensors.";
    }
    return parameter_device_tensors_[index].second;
  }

  void set_user_cnt(size_t outer_idx, size_t inner_idx, size_t cnt) {
    if (outer_idx >= user_cnts_.size()) {
      MS_LOG(EXCEPTION) << "Outer idx " << outer_idx << " is larger than user cnt size " << user_cnts_.size();
    }
    auto &user_cnt = user_cnts_[outer_idx];
    if (inner_idx >= user_cnt.size()) {
      MS_LOG(EXCEPTION) << "Inner idx " << inner_idx << " is larger than user cnt size " << user_cnt.size();
    }
    user_cnt[inner_idx] = cnt;
  }

  void increase_user_cnt(size_t outer_idx, size_t inner_idx) {
    if (outer_idx >= user_cnts_.size()) {
      MS_LOG(EXCEPTION) << "Outer idx " << outer_idx << " is larger than user cnt size " << user_cnts_.size();
    }
    auto &user_cnt = user_cnts_[outer_idx];
    if (inner_idx >= user_cnt.size()) {
      MS_LOG(EXCEPTION) << "Inner idx " << inner_idx << " is larger than user cnt size " << user_cnt.size();
    }
    user_cnt[inner_idx]++;
  }

  void insert_non_weight_ref_max_inputs(size_t index) {
    if (index >= parameter_device_tensors_.size()) {
      MS_LOG(EXCEPTION) << "Parameter position is larger than the size of parameter device tensors.";
    }
    non_weight_ref_max_inputs_.insert(index);
  }

  std::set<size_t> get_non_weight_ref_max_inputs() { return non_weight_ref_max_inputs_; }

  // Reset the prepare state at the step beginning.
  void ResetPrepareState() {
    for (size_t i = 0; i < parameter_device_tensors_.size(); ++i) {
      auto &device_tensors = parameter_device_tensors_[i];
      device_tensors.second = false;
    }
  }

  void ResetAddrRefCount(size_t index, DeviceTensorType value_type) {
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

  // Fetch device tensor with index from parameter_device_tensors_.
  DeviceTensorPtr FetchInput(size_t index, DeviceTensorType value_type) const {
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

  std::vector<DeviceTensorPtr> FetchInput(size_t index) const {
    if (index >= parameter_device_tensors_.size()) {
      MS_LOG(EXCEPTION) << "Fetch parameter position is larger than the size of parameter device tensors.";
    }
    std::shared_lock<std::shared_mutex> lock(param_mutex_);
    return parameter_device_tensors_[index].first;
  }

  // Refresh device tensor of the position in parameter_device_tensors_.
  void RefreshInput(size_t index, const std::vector<DeviceTensorPtr> &values, const std::vector<size_t> &user_cnt) {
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

  // Push the device tensor and user count to parameter_device_tensors_.
  void Push(const std::vector<DeviceTensorPtr> &values) {
    std::unique_lock<std::shared_mutex> lock(param_mutex_);
    parameter_device_tensors_.emplace_back(values, false);
    user_cnts_.emplace_back(std::vector<size_t>(values.size(), 0));
  }

  void Push(size_t index, const DeviceTensorPtr &value, DeviceTensorType value_type, size_t cnt) {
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

  // Fetch Tensor with index from input_args_.
  TensorPtr FetchTensor(size_t args_index, const KernelWithIndex &node) const {
    const auto &tensor = FetchInputTensorByArg(*input_args_, args_index, node);
    return tensor;
  }

  void Clear() {
    std::unique_lock<std::shared_mutex> lock(param_mutex_);
    parameter_device_tensors_.clear();
  }

  // Release non weight input data at the end of run graph.
  void ReleaseNonWeightInput() {
    for (auto index : non_weight_ref_max_inputs_) {
      auto &device_tensors = parameter_device_tensors_[index].first;
      for (size_t i = 0 : i < device_tensors.size(); ++i) {
        if (device_tensors[i] == nullptr) {
          continue;
        }
        if (device_tensors[i]->original_ref_count() == SIZE_MAX && !device_tensors[i]->is_ptr_persisted()) {
          parameter_device_tensors_[index].first.at(i) = nullptr;
        }
      }
    }
  }

 private:
  // The input args refresh in every step.
  VectorRef *input_args_;
  // The device tensors used for launch and transfer between actors, each position contains device tensor of
  // different device types but from same front node. Besides, mark whether the device tensor of each
  // position is data prepared.
  std::vector<std::pair<std::vector<DeviceTensorPtr>, bool>> parameter_device_tensors_;
  // The user cnts are used to update ref count of device tensors, the size of user_cnts_ and
  // parameter_device_tensors_ are the same.
  std::vector<std::vector<size_t>> user_cnts_;
  // Record non-weight ref max input, so that do not tranverse the store when releasing data.
  std::set<size_t> non_weight_ref_max_inputs_;
  // Read/Write lock for map.
  mutable std::shared_mutex param_mutex_;
};
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_GRAPH_PARAMETER_STORE_H_
