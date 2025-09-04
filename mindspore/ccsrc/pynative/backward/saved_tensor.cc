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

#include "pynative/backward/saved_tensor.h"
#include <memory>
#include <algorithm>
#include "include/common/pynative/variable.h"
#include "include/common/pynative/common_utils.h"
namespace mindspore::pynative::autograd {
namespace {
inline bool isFromTensor(const TensorPtr &tensor) {
  return tensor->source_type() == ops::DT_BEGIN || tensor->source_type() == ops::DT_TENSOR;
}
}  // namespace

SavedTensor::SavedTensor(const TensorPtr &tensor, bool is_output, bool is_view_inplace, size_t seq_nr, bool is_custom)
    : is_output_(is_output), is_view_inplace_(is_view_inplace), is_custom_(is_custom), seq_nr_(seq_nr) {
  is_leaf_ = tensor->is_leaf();
  version_ = tensor->version().current_version();
  MS_LOG(DEBUG) << "Pack Saved Tensor for tensor T" << std::to_string(tensor->id()) << ", is_output: " << is_output
                << ", is_view_inplace: " << is_view_inplace << ", is_leaf_: " << is_leaf_
                << ", version: " << std::to_string(version_) << ", seq_nr: " << std::to_string(seq_nr_);
  if (is_view_inplace) {
    weak_grad_node_ = impl::GetUnsafeGradNodeImpl(tensor);
  }

  saved_tensor_hook_ = DefaultSavedTensorHookUtil::IsEnabled() ? DefaultSavedTensorHookUtil::GetTopHook() : nullptr;
  if (saved_tensor_hook_ && isFromTensor(tensor)) {
    SaveMetaData(tensor);
    saved_tensor_hook_->RunPackHook(CommonUtils::ShallowCopyAndDetachForTensor(tensor));
    if (tensor->version().current_version() != version_) {
      MS_LOG(EXCEPTION) << "Pack hook inputs cannot be modified in-place, as this may cause unexpected side effects.";
    }
    return;
  }

  if (!is_output_ || is_leaf_) {
    data_ = tensor;
    saved_original_ = true;
    return;
  }

  SaveMetaData(tensor);
  data_ = CommonUtils::ShallowCopyAndDetachForTensor(tensor);
}

SavedTensor::SavedTensor(const TensorPtr &tensor, bool is_output, size_t seq_nr, bool is_custom)
    : SavedTensor(tensor, is_output, false, seq_nr, is_custom) {}

ValuePtr SavedTensor::UnWrap(const BackwardNodePtr &grad_node) { return UnWrapToTensor(grad_node); }

TensorPtr SavedTensor::UnWrapToTensor(const BackwardNodePtr &saved_for) {
  MS_EXCEPTION_IF_NULL(saved_for);
  MS_LOG(DEBUG) << "UnWrap Saved Tensor for " << saved_for->UniqueId();

  BackwardNodePtr gn;
  if (is_view_inplace_) {
    gn = weak_grad_node_.lock();
  } else if (saved_tensor_hook_ == nullptr) {
    gn = saved_original_ ? impl::GetUnsafeGradNodeImpl(data_) : nullptr;
  } else {
    gn = grad_node_;
  }

  if (!is_leaf_ && gn == nullptr) {
    if (!is_output_) {
      MS_LOG(EXCEPTION) << "Trying to use a saved tensor that has been detached in-place, This is not supported, "
                           "please use out-of-place detach instead";
    }
    gn = saved_for;
  }

  if (saved_tensor_hook_ == nullptr) {
    CheckVersion(saved_for->name());
  }

  if (saved_original_) {
    return data_;
  }

  auto data = saved_tensor_hook_ ? saved_tensor_hook_->RunUnpackHook() : data_;
  // Must create a new tensor here:
  // Using the original `data` would introduce a cycle
  // (data -> saved_for -> data), causing a circular reference
  // and potential memory leak. Therefore, we use
  // ShallowCopyAndDetachForTensor to break the cycle.
  data = CommonUtils::ShallowCopyAndDetachForTensor(data);
  // recover
  auto auto_grad_meta_data = std::make_shared<AutoGradMetaData>(gn);
  auto_grad_meta_data->set_output_index(output_index_);
  auto_grad_meta_data->set_grad_node(gn);
  data->set_auto_grad_meta_data(auto_grad_meta_data);
  return data;
}

void SavedTensor::Clear() {
  saved_tensor_hook_.reset();
  grad_node_.reset();
  data_.reset();
}

void SavedTensor::SaveMetaData(const TensorPtr &tensor) {
  output_index_ = tensor->output_index();
  if (!is_output_) {
    grad_node_ = impl::GetUnsafeGradNodeImpl(tensor);
  }
}

void SavedTensor::CheckVersion(const std::string &grad_node_name) {
  auto cur_version = data_->version().current_version();
  if (cur_version != version_) {
    std::stringstream error_msg;
    error_msg << "One of the Tensor needed for gradient computation has been "
                 "modified by an inplace operation, which is the ";
    if (is_custom_) {
      error_msg << std::to_string(seq_nr_) << " 's custom saved tensor of ";
    } else if (is_output_) {
      error_msg << std::to_string(seq_nr_) << " 's output of ";
    } else {
      error_msg << std::to_string(seq_nr_) << " 's input of ";
    }
    error_msg << grad_node_name << "; and its version is " << cur_version << " , expected version " << version_;
    MS_LOG(EXCEPTION) << error_msg.str();
  }
}
}  // namespace mindspore::pynative::autograd