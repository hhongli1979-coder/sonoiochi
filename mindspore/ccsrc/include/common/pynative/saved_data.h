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

#ifndef MINDSPORE_CCSRC_INCLUDE_COMMON_PYNATIVE_SAVED_DATA_H_
#define MINDSPORE_CCSRC_INCLUDE_COMMON_PYNATIVE_SAVED_DATA_H_

#include "ir/anf.h"
#include "ir/tensor.h"
#include "include/common/visible.h"
#include "include/common/pynative/variable.h"
#include "include/common/pynative/saved_tensor_hook.h"

namespace mindspore::pynative::autograd {
class COMMON_EXPORT SavedData {
 public:
  virtual ValuePtr UnWrap(const BackwardNodePtr &grad_node) = 0;
  virtual ~SavedData() = default;
};

using SavedDataPtr = std::unique_ptr<SavedData>;
using SavedDataPtrList = std::vector<SavedDataPtr>;

class COMMON_EXPORT SavedValue : public SavedData {
 public:
  explicit SavedValue(const ValuePtr &value) : data_(value) {}
  ValuePtr UnWrap(const BackwardNodePtr &grad_node) override { return data_; }
  ~SavedValue() override = default;

 private:
  ValuePtr data_;
};

using PlaceHoldTensor = SavedValue;

class COMMON_EXPORT SavedTensor final : public SavedData {
 public:
  explicit SavedTensor(const TensorPtr &tensor, bool is_output, bool is_view_inplace);
  ValuePtr UnWrap(const BackwardNodePtr &grad_node) override;
  ~SavedTensor() override = default;

 private:
  void SaveMetaData(const TensorPtr &tensor);

  bool is_output_;
  bool is_view_inplace_;
  bool is_leaf_;
  bool is_original_{false};
  size_t output_index_{0};
  size_t version_;

  TensorPtr data_;
  BackwardNodePtr grad_node_;
  std::weak_ptr<BackwardNode> weak_grad_node_;
  std::unique_ptr<PySavedTensorHook> saved_tensor_hook_;
};

COMMON_EXPORT SavedDataPtr CreateSavedData(const ValuePtr &value, bool is_output, bool is_inplace = false);
COMMON_EXPORT SavedDataPtrList CreateSavedDataList(const ValuePtrList &values, bool is_output, bool is_inplace = false);
COMMON_EXPORT ValuePtrList UnpackSavedDataList(const SavedDataPtrList &saved_datas, const BackwardNodePtr &grad_node = nullptr);
}  // namespace mindspore::pynative::autograd

#endif  // MINDSPORE_CCSRC_INCLUDE_COMMON_PYNATIVE_SAVED_DATA_H_