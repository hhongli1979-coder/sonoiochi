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

#include "pynative/backward/saved_data.h"
#include <memory>
#include <algorithm>
#include "include/common/pynative/variable.h"
#include "include/common/pynative/common_utils.h"

namespace mindspore::pynative::autograd {

SavedTensor::SavedTensor(const TensorPtr &tensor, bool is_output, bool is_view_inplace, size_t seq_nr, bool is_custom)
    : SavedValue(nullptr),
      is_output_(is_output),
      is_view_inplace_(is_view_inplace),
      is_custom_(is_custom),
      seq_nr_(seq_nr) {
  is_leaf_ = tensor->is_leaf();
  version_ = tensor->version().current_version();
  if (is_view_inplace) {
    weak_grad_node_ = impl::GetUnsafeGradNodeImpl(tensor);
  }

  saved_tensor_hook_ = DefaultSavedTensorHookUtil::GetTopHook();
  if (saved_tensor_hook_) {
    SaveMetaData(tensor);
    saved_tensor_hook_->RunPackHook(CommonUtils::ShallowCopyAndDetachForTensor(tensor));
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

ValuePtr SavedTensor::UnWrap(const BackwardNodePtr &grad_node) { return UnWrapToTensor(grad_node); }

TensorPtr SavedTensor::UnWrapToTensor(const BackwardNodePtr &saved_for) {
  MS_EXCEPTION_IF_NULL(saved_for);
  TensorPtr tensor_data{nullptr};
  if (data_ != nullptr) {
    tensor_data = data_->cast<TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor_data);
  }

  BackwardNodePtr gn;
  if (is_view_inplace_) {
    gn = weak_grad_node_.lock();
  } else if (saved_tensor_hook_ == nullptr) {
    gn = saved_original_ ? impl::GetUnsafeGradNodeImpl(tensor_data) : nullptr;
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
    CheckVersion(tensor_data, saved_for->name());
  }

  if (saved_original_) {
    return tensor_data;
  }

  auto data = saved_tensor_hook_ ? saved_tensor_hook_->RunUnpackHook() : tensor_data;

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

void SavedTensor::CheckVersion(const TensorPtr &tensor_data, const std::string &grad_node_name) {
  auto cur_version = tensor_data->version().current_version();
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
  }
}

SavedValueSeq::SavedValueSeq(const ValueSequencePtr &value_sequence, bool is_output, size_t seq_nr)
    : SavedValue(nullptr) {
  if (!(*value_sequence)[0]->isa<Tensor>()) {
    data_ = value_sequence;
    return;
  }

  for (size_t i = 0; i < value_sequence->size(); i++) {
    auto value = (*value_sequence)[i];
    auto tensor = value->cast<TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    if (tensor->used_in_bprop_graph()) {
      saved_original_ = false;
      saved_values_.emplace_back(std::make_unique<SavedTensor>(tensor, is_output, false, seq_nr));
    } else {
      saved_values_.emplace_back(std::make_unique<PlaceHoldTensor>(tensor));
    }
  }

  if (saved_original_) {
    data_ = value_sequence;
    saved_values_.clear();
  }
}

ValuePtr SavedValueSeq::UnWrap(const BackwardNodePtr &grad_node) {
  if (saved_original_) {
    return data_;
  }
  ValuePtrList res;
  res.reserve(saved_values_.size());
  for (const auto &saved_value : saved_values_) {
    res.emplace_back(saved_value->UnWrap(grad_node));
  }
  return std::make_shared<ValueTuple>(res);
}

SavedValuePtr CreateSavedData(const ValuePtr &value, bool is_output, bool is_inplace, size_t seq_nr) {
  if (value->isa<Tensor>()) {
    const auto tensor = value->cast<TensorPtr>();
    if (tensor->used_in_bprop_graph()) {
      bool is_view_inplace = false;
      if (is_inplace) {
        is_view_inplace = impl::GetViewAutogradMetaImpl(tensor) != nullptr;
      }
      return std::make_unique<SavedTensor>(tensor, is_output, is_view_inplace, seq_nr);
    }
    return std::make_unique<PlaceHoldTensor>(tensor);
  }

  if (value->isa<ValueSequence>()) {
    return std::make_unique<SavedValueSeq>(value->cast<ValueSequencePtr>(), is_output, seq_nr);
  }

  return std::make_unique<SavedValue>(value);
}


ValuePtrList UnpackSavedDataList(const SavedDataPtrList &saved_datas, const BackwardNodePtr &grad_node) {
  ValuePtrList res;
  res.reserve(saved_datas.size());
  std::transform(saved_datas.begin(), saved_datas.end(), std::back_inserter(res),
                 [grad_node](const SavedDataPtr &saved_data) { return saved_data->UnWrap(grad_node); });
  return res;
}

void ReleaseSavedDataList(const SavedDataPtrList &saved_datas) {
  for (auto &saved_data : saved_datas) {
    saved_data->Clear();
  }
}
}  // namespace mindspore::pynative::autograd
