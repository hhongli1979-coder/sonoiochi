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

#include "include/common/pynative/saved_data.h"
#include "include/common/pynative/saved_tensor_hook.h"
#include "include/common/pynative/variable.h"
#include "include/common/pynative/common_utils.h"

namespace mindspore::pynative::autograd {

SavedTensor::SavedTensor(const TensorPtr &tensor, bool is_output, bool is_view_inplace)
    : is_output_(is_output), is_view_inplace_(is_view_inplace) {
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
    is_original_ = true;
    return;
  }

  SaveMetaData(tensor);
  data_ = CommonUtils::ShallowCopyAndDetachForTensor(tensor);
}

ValuePtr SavedTensor::UnWrap(const BackwardNodePtr &grad_node) {
  BackwardNodePtr gn;
  if (is_view_inplace_) {
    gn = weak_grad_node_.lock();
  } else if (saved_tensor_hook_ == nullptr) {
    gn = is_original_ ? impl::GetUnsafeGradNodeImpl(data_) : nullptr;
  } else {
    gn = grad_node_;
  }
  if (!is_leaf_ && gn == nullptr) {
    MS_EXCEPTION_IF_CHECK_FAIL(grad_node != nullptr, "Trying to use a saved tensor that has been detached in-place");
    gn = grad_node;
  }

  if (saved_tensor_hook_ == nullptr) {
    if (data_->version().current_version() != version_) {
      MS_LOG(EXCEPTION) << "Check Version Error";
    }
  }

  if (is_original_) {
    return data_;
  }

  auto data = saved_tensor_hook_ ? saved_tensor_hook_->RunUnpackHook() : data_;

  // recover
  auto auto_grad_meta_data = std::make_shared<AutoGradMetaData>(grad_node);
  auto_grad_meta_data->set_output_index(output_index_);
  auto_grad_meta_data->set_grad_node(gn);
  data->set_auto_grad_meta_data(auto_grad_meta_data);
  return data;
}

void SavedTensor::SaveMetaData(const TensorPtr &tensor) {
  output_index_ = tensor->output_index();
  if (!is_output_) {
    grad_node_ = impl::GetUnsafeGradNodeImpl(tensor);
  }
}

SavedDataPtr CreateSavedData(const ValuePtr &value, bool is_output, bool is_inplace) {
  if (value->isa<Tensor>()) {
    const auto tensor = value->cast<TensorPtr>();
    if (tensor->used_in_bprop_graph()) {
      bool is_view_inplace = false;
      if (is_inplace) {
        is_view_inplace = impl::GetViewAutogradMetaImpl(tensor) != nullptr;
      }
      return std::make_unique<SavedTensor>(tensor, is_output, is_view_inplace);
    }
    return std::make_unique<PlaceHoldTensor>(tensor);
  }
  return std::make_unique<SavedValue>(value);
}

SavedDataPtrList CreateSavedDataList(const ValuePtrList &values, bool is_output, bool is_inplace) {
  SavedDataPtrList saved_datas;
  for (const auto &v : values) {
    saved_datas.emplace_back(CreateSavedData(v, is_output, is_inplace));
  }
  return saved_datas;
}

ValuePtrList UnpackSavedDataList(const SavedDataPtrList &saved_datas, const BackwardNodePtr &grad_node) {
  ValuePtrList res;
  res.reserve(saved_datas.size());
  std::transform(saved_datas.begin(), saved_datas.end(), std::back_inserter(res), [grad_node](const SavedDataPtr &saved_data) {
    MS_EXCEPTION_IF_NULL(saved_data);
    return saved_data->UnWrap(grad_node);
  });
  return res;
}
}  // namespace mindspore::pynative::autograd