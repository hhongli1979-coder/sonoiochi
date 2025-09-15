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

#ifndef MINDSPORE_CCSRC_PYNATIVE_BACKWARD_SAVED_DATA_H_
#define MINDSPORE_CCSRC_PYNATIVE_BACKWARD_SAVED_DATA_H_

#include <memory>
#include <vector>
#include "ir/anf.h"
#include "ir/tensor.h"
#include "include/common/pynative/variable.h"
#include "pynative/backward/hook/saved_tensor_hook.h"

namespace mindspore::pynative::autograd {
class SavedValue {
 public:
  explicit SavedValue(const ValuePtr &value) : data_(value) {}
  virtual ValuePtr UnWrap(const BackwardNodePtr &saved_for) { return data_; }
  virtual void Clear() {}
  virtual ~SavedValue() = default;

 protected:
  ValuePtr data_;
};

using SavedValuePtr = std::unique_ptr<SavedValue>;
using SavedValuePtrList = std::vector<SavedValuePtr>;

using PlaceHoldTensor = SavedValue;

class SavedTensor final : public SavedValue {
 public:
  SavedTensor(const TensorPtr &tensor, bool is_output, bool is_view_inplace, size_t seq_nr, bool is_custom = false);
  ValuePtr UnWrap(const BackwardNodePtr &grad_node) override;
  TensorPtr UnWrapToTensor(const BackwardNodePtr &saved_for);
  void Clear() override;
  ~SavedTensor() override = default;

 private:
  void SaveMetaData(const TensorPtr &tensor);
  void CheckVersion(const TensorPtr &tensor_data, const std::string &grad_node_name);

  bool is_output_;
  bool is_view_inplace_;
  bool is_leaf_;
  bool is_custom_;
  bool saved_original_{false};

  size_t output_index_{0};
  size_t version_;
  size_t seq_nr_;

  BackwardNodePtr grad_node_;
  std::weak_ptr<BackwardNode> weak_grad_node_;
  std::unique_ptr<PySavedTensorHook> saved_tensor_hook_;
};

using SavedTensorPtr = std::unique_ptr<SavedTensor>;
using SavedTensorPtrList = std::vector<SavedTensorPtr>;

class SavedValueSeq final : public SavedValue {
 public:
  SavedValueSeq(const ValueSequencePtr &value_sequence, bool is_output, size_t seq_nr);
  ValuePtr UnWrap(const BackwardNodePtr &grad_node) override;
  void Clear() override;
  ~SavedValueSeq() override = default;

 private:
  SavedValuePtrList saved_values_;
  bool saved_original_{true};
};

SavedDataPtr CreateSavedData(const ValuePtr &value, bool is_output, bool is_inplace, size_t seq_nr);
SavedDataPtrList CreateSavedDataList(const ValuePtrList &values, bool is_output, bool is_inplace);
ValuePtrList UnpackSavedDataList(const SavedDataPtrList &saved_datas, const BackwardNodePtr &grad_node);
void ReleaseSavedDataList(const SavedDataPtrList &saved_datas);
}  // namespace mindspore::pynative::autograd

#endif  // MINDSPORE_CCSRC_PYNATIVE_BACKWARD_SAVED_DATA_H_
