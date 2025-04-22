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

#include <algorithm>
#include <string>
#include "runtime/graph_scheduler/device_tensor_copy_store.h"
#include "runtime/graph_scheduler/actor/actor_common.h"
#include "runtime/hardware/device_context_manager.h"
#include "utils/ms_context.h"
#include "utils/llm_manager.h"
#include "runtime/device/res_manager/hal_res_manager.h"

namespace mindspore {
namespace runtime {
bool GraphParameterStore::IsWeight(size_t outer_index) {
  if (outer_index >= is_weights_.size()) {
    MS_LOG(ERROR) << "Index " << outer_index << ", is out of range of outer size: " << is_weights_.size();
    return false;
  }
  return is_weights_[outer_index];
}

void GraphParameterStore::SetPositionTensor(size_t outer_index, bool is_tensor) {
  if (outer_index >= is_tensors_.size()) {
    MS_LOG(ERROR) << "Index " << outer_index << ", is out of range of outer size: " << is_tensors_.size();
    return;
  }
  is_tensors_[outer_index] = is_tensor;
}

bool GraphParameterStore::GetPositionTensor(size_t outer_index) { return is_tensors_[outer_index]; }

void GraphParameterStore::SetParameterUsedTimes(size_t outer_index, size_t inner_index, size_t times) {
  parameter_used_times_[outer_index][inner_index] = times;
}

bool GraphParameterStore::IsConcurrentlyUse(size_t outer_index, size_t inner_index) {
  return parameter_used_times_[outer_index][inner_index] > 1;
}

void GraphParameterStore::SetFrontNodeToIndex(const AnfNodePtr &node, size_t index) {
  MS_EXCEPTION_IF_NULL(node);
  const auto &iter = front_node_to_index_.find(node.get());
  if (iter != front_node_to_index_.end()) {
    MS_LOG(INFO) << "Update index for front node " << node->DebugString() << " in graph parameter store.";
    iter->second = index;
  }
  if (index >= is_weights_.size()) {
    MS_LOG(ERROR) << "Index " << index << ", is out of range of outer size: " << is_weights_.size();
    return;
  }
  if (node->isa<Parameter>() && common::AnfAlgo::IsParameterWeight(node->cast<ParameterPtr>())) {
    is_weights_[index] = true;
  }
  front_node_to_index_.emplace(node.get(), index);
  index_to_front_node_.emplace(index, node.get());
}

void GraphParameterStore::InsertTensorDataIntoCallback(const TensorDataPtr &tensor_data, size_t outer_index,
                                                       size_t inner_index) {
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  tensor_data_in_callback_[outer_index][inner_index] = tensor_data;
}

void GraphParameterStore::InsertDeviceTensorIntoCallback(const DeviceTensorPtr &device_tensor, size_t outer_index,
                                                         size_t inner_index) {
  if (IsDeviceTensorInCallback(outer_index, inner_index)) {
    return;
  }
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  device_tensor_in_callback_[outer_index][inner_index] = device_tensor;
}

bool GraphParameterStore::IsDeviceTensorInCallback(size_t outer_index, size_t inner_index) {
  std::shared_lock<std::shared_mutex> lock(param_mutex_);
  return device_tensor_in_callback_[outer_index][inner_index] != nullptr;
}

void GraphParameterStore::SetNonWeightRefMaxInputs(size_t outer_index, size_t inner_index) {
  if (IsNonWeightRefMaxInputs(outer_index, inner_index)) {
    return;
  }
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  non_weight_ref_max_inputs_[outer_index][inner_index] = true;
}

bool GraphParameterStore::IsNonWeightRefMaxInputs(size_t outer_index, size_t inner_index) {
  std::shared_lock<std::shared_mutex> lock(param_mutex_);
  return non_weight_ref_max_inputs_[outer_index][inner_index];
}

void GraphParameterStore::ResetPrepareState() {
  for (size_t i = 0; i < parameter_kernel_tensors_.size(); ++i) {
    auto &kernel_tensors = parameter_kernel_tensors_[i];
    for (size_t j = 0; j < kernel_tensors.size(); ++j) {
      kernel_tensors[j].second.second = false;
    }
  }
}

void GraphParameterStore::ResetAddrRefCount(size_t outer_index, size_t inner_index) {
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  auto &kernel_tensor_with_info = parameter_kernel_tensors_[outer_index][inner_index];
  bool is_ref_count_max = kernel_tensor_with_info.second.first == SIZE_MAX;

  if (kernel_tensor_with_info.first != nullptr) {
    auto &device_tensor = kernel_tensor_with_info.first->device_address();
    if (device_tensor != nullptr) {
      auto user_cnt = kernel_tensor_with_info.second.first;
      device_tensor->set_original_ref_count(user_cnt);
      device_tensor->ResetRefCount();
      if (user_cnt > 0) {
        // When allocate memory, the ref count would be increase, so it should be decrease here.
        if (is_ref_count_max) {
          device_tensor->set_new_ref_count(SIZE_MAX);
        } else {
          static std::string name = "Parameter store";
          device_tensor->IncreaseNewRefCount(name, user_cnt - 1);
        }
        device_tensor->ClearFlag(device::kDeviceAddressFlagNotUsed);
        MS_LOG(DEBUG) << "Parameter store set new ref count:" << user_cnt - 1
                      << " for device address:" << device_tensor->PrintInfo();
      } else {
        MS_LOG(DEBUG) << "User count:0 for parameter store outer index:" << outer_index
                      << " inner index:" << inner_index << " for device address:" << device_tensor;
      }
      return;
    }
  }
}

KernelTensorPtr GraphParameterStore::Fetch(size_t outer_index, size_t inner_index) {
  std::shared_lock<std::shared_mutex> lock(param_mutex_);
  const auto &kernel_tensor_with_info = parameter_kernel_tensors_[outer_index][inner_index];
  return kernel_tensor_with_info.first;
}

const std::function<void(size_t)> &GraphParameterStore::GetAsyncMemcpyFun(size_t outer_index,
                                                                          size_t inner_index) const {
  return async_copy_funcs_[outer_index][inner_index];
}

void GraphParameterStore::SetAsyncMemcpyFun(size_t outer_index, size_t inner_index,
                                            std::function<void(size_t)> &&func) {
  async_copy_funcs_[outer_index][inner_index] = std::move(func);
}

void GraphParameterStore::Push(size_t outer_index, size_t inner_index, const KernelTensorPtr &value, size_t cnt) {
  CheckIndexValid(outer_index, inner_index);
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  auto &kernel_tensor_with_info = parameter_kernel_tensors_[outer_index][inner_index];
  kernel_tensor_with_info.first = value;
  kernel_tensor_with_info.second.first = cnt;
  if (value->device_address()) {
    parameter_device_names_[outer_index][inner_index] = value->device_address()->device_name();
  }
}

std::string GraphParameterStore::GetParameterDeviceName(size_t outer_index, size_t inner_index) const {
  return parameter_device_names_[outer_index][inner_index];
}

Tensor *GraphParameterStore::FetchTensor(size_t args_index, const KernelWithIndex &node) const {
  // Process tensor types that are frequently used to speed up fetchtensor performance.
  if (is_tensors_[args_index]) {
    auto tensor = utils::cast<tensor::TensorPtr>((*input_args_)[args_index]);
    MS_EXCEPTION_IF_NULL(tensor);
    return tensor.get();
  }

  if (args_index >= buffers_.size()) {
    MS_LOG(EXCEPTION) << "Index " << args_index << " is out of buffers range " << buffers_.size() << ".";
  }
  TensorPtr tensor = nullptr;
  if (buffers_[args_index].size() > 0) {
    if (node.second >= buffers_[args_index].size()) {
      MS_LOG(EXCEPTION) << "Node position " << node.second << " is out of buffers position "
                        << buffers_[args_index].size() << " range.";
    }
    tensor = buffers_[args_index][node.second];
  } else {
    tensor = FetchInputTensorByArgForStore(*input_args_, args_index, node);
  }
  MS_EXCEPTION_IF_NULL(tensor);
  return tensor.get();
}

bool GraphParameterStore::RecordGraphInputsAndIsDyn(const std::vector<size_t> &input_index,
                                                    const std::vector<ParameterPtr> &parameters) {
  bool isDyn = false;
  auto &llm_manager = LLMManager::GetInstance();
  for (size_t l = 0; l < input_index.size(); ++l) {
    auto i = input_index[l];
    auto origin_parameter = parameters[l];
    MS_EXCEPTION_IF_NULL(origin_parameter);
    auto buffer_inner_size = buffers_[i].size();
    // List tensor input do not compare shape.
    if (buffer_inner_size != 1) {
      continue;
    }
    const auto &input_tensor = buffers_[i][0];
    if (input_tensor == nullptr) {
      MS_LOG(ERROR) << "The input tensor is nullptr for arg outer index: " << i;
      continue;
    }
    if (!isDyn) {
      if (host_tensors_shape_[i] != input_tensor->shape() || input_tensor->shape().empty()) {
        isDyn = true;
      }
    }
    host_tensors_shape_[i] = input_tensor->shape();
    input_tensor->set_name(origin_parameter->fullname_with_scope());
    llm_manager.add_graph_input(origin_parameter->fullname_with_scope(), input_tensor->data_ptr());
  }
  return isDyn;
}

void AddCopyDataCallBack(const std::vector<std::vector<TensorDataPtr>> &tensor_data_in_callback,
                         const std::vector<std::vector<DeviceTensorPtr>> &device_tensor_in_callback) {
  device::CallbackFunc callback_func = [tensor_data_in_callback, device_tensor_in_callback]() {
    // Clear buffer automatically.
  };

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  device::ResKey res_key{device::GetDeviceTypeByName(device_name), device_id};
  auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);
  res_manager->BindDeviceToCurrentThread(false);
  auto callback_ret = res_manager->LaunchCallback(callback_func, kDefaultStreamIndex);
  if (!callback_ret) {
    MS_LOG(EXCEPTION) << "Async Copy memory launch callback failed";
  }
}

void GraphParameterStore::ReleaseData() {
  ProfilerRecorder profiler(ProfilerModule::kRuntime, ProfilerEvent::kReleaseResource, "GraphParameterStore");
  // Add copy data callback to avoid release data before async copy finished.
  std::unique_lock<std::shared_mutex> lock(param_mutex_);
  AddCopyDataCallBack(tensor_data_in_callback_, device_tensor_in_callback_);
  for (auto &tensor_data : tensor_data_in_callback_) {
    auto size = tensor_data.size();
    tensor_data.clear();
    tensor_data.resize(size);
  }
  for (auto &device_tensor : device_tensor_in_callback_) {
    auto size = device_tensor.size();
    device_tensor.clear();
    device_tensor.resize(size);
  }

  for (size_t outer_index = 0; outer_index < non_weight_ref_max_inputs_.size(); ++outer_index) {
    for (size_t inner_index = 0; inner_index < non_weight_ref_max_inputs_[outer_index].size(); ++inner_index) {
      if (!non_weight_ref_max_inputs_[outer_index][inner_index]) {
        continue;
      }
      std::pair<size_t, size_t> position{outer_index, inner_index};
      auto &kernel_tensor_with_info = parameter_kernel_tensors_[outer_index][inner_index];
      auto &kernel_tensor = kernel_tensor_with_info.first;
      if (kernel_tensor != nullptr) {
        auto &device_tensor = kernel_tensor->device_address();
        if (device_tensor != nullptr && device_tensor->original_ref_count() == SIZE_MAX &&
            !device_tensor->is_ptr_persisted()) {
          MS_LOG(DEBUG) << "Set store device tensor: " << device_tensor.get() << " ptr null, outer idx: " << outer_index
                        << ", inner idx: " << inner_index << ", info: " << device_tensor->PrintInfo();
          release_data_info_[{position}] = {kernel_tensor->GetType(), device_tensor->GetNodeIndex()};
          kernel_tensor->set_device_address(nullptr);
        }
      }
    }
  }

  for (auto &buffer : buffers_) {
    buffer.clear();
  }
  buffers_.clear();

  input_args_ = nullptr;
}

void GraphParameterStore::FillBuffer(size_t idx, const std::vector<TensorPtr> &tensors) {
  if (idx >= (*input_args_).size()) {
    MS_LOG(EXCEPTION) << "Index is out of buffer range.";
  }
  if (buffers_[idx].size() > 0) {
    return;
  }
  buffers_[idx] = tensors;
}

std::pair<bool, std::pair<TypePtr, KernelWithIndex>> GraphParameterStore::GetReleasePositionInfo(
  const DeviceTensorPosition &position) {
  const auto &iter = release_data_info_.find({position});
  if (iter == release_data_info_.end()) {
    MS_LOG(INFO) << "Can not find type in store, where outer index: " << position.first
                 << ", inner index: " << position.second;
    return std::make_pair(false, std::make_pair(nullptr, std::make_pair(nullptr, 0)));
  }
  return std::make_pair(true, iter->second);
}
}  // namespace runtime
}  // namespace mindspore
