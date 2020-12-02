/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "include/ms_tensor.h"

#include "src/common/log_adapter.h"
#include "schema/model_generated.h"
#include "src/tensor.h"
#include "src/tensorlist.h"

namespace mindspore {
namespace lite {

TensorList::TensorList(TypeId dtype, size_t ele_num, std::vector<int> element_shape,
                       std::vector<std::vector<int> > tensor_shape)
    : Tensor(dtype, std::vector<int>()),
      elementsNum_(ele_num),
      element_shape_(element_shape),
      tensor_shape_(tensor_shape) {}

TensorList::~TensorList() {
  if (this->data_ != nullptr) {
    this->FreeData();
  }
}

TensorList &TensorList::operator=(const TensorList &src) {
  if (&src == this) {
    return *this;
  }
  auto ret = CopyTensorList(src, true);
  if (ret == RET_ERROR) {
    MS_LOG(ERROR) << "CopyTensorList error!";
    MS_ASSERT(false);
  }
  return *this;
}

int TensorList::CopyTensorList(const TensorList &src, bool copy_data) {
  this->data_type_ = src.data_type_;
  this->elementsNum_ = src.elementsNum_;
  this->element_shape_ = src.element_shape_;
  this->tensor_shape_ = src.tensor_shape_;
  this->max_num_elements_ = src.max_num_elements_;
  if (copy_data) {
    auto ret = CopyTensorData(src);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "CopyTensorData error";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorList::CopyTensorData(const TensorList &src) {
  if (src.tensors_ == nullptr) {
    MS_LOG(ERROR) << "tensors_ of src tensorlist is nullptr";
    return RET_PARAM_INVALID;
  }
  if (this->tensors_ == nullptr) {
    auto ret = this->MallocData();
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "CopyTensorData: MallocData error!";
      return RET_ERROR;
    }
  }
  for (int i = 0; i < this->elementsNum_; ++i) {
    auto dst_ptr = this->tensors_->values_[i];
    auto src_ptr = src.tensors_->values_[i];
    auto ret = dst_ptr->CopyTensorData(*src_ptr);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "CopyTensorData[:" << i << "] is error!";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorList::MallocData() {
  if (!(elementsNum_ == element_shape_.size() && elementsNum_ == tensor_shape_.size())) {
    MS_LOG(ERROR) << "elementsNum_:" << elementsNum_ << " element_shape_.size():" << element_shape_.size()
                  << " tensor_shape_.size():" << tensor_shape_.size() << " must be equal!";
    return RET_ERROR;
  }
  if (this->tensors_ != nullptr) {
    MS_LOG(INFO) << "tensors_ ptr is not null";
    return RET_OK;
  }
  this->tensors_ = new Tensors;
  if (this->tensors_ == nullptr) {
    MS_LOG(ERROR) << "Malloc tensorlist failed, size=" << this->Size();
    return RET_ERROR;
  }
  if (this->Size() != this->tensor_shape_.size()) {
    MS_LOG(ERROR) << "Malloc tensorlist failed: Size():" << this->Size()
                  << " must be equal to tensor_shape.size():" << this->tensor_shape_.size();
    return RET_ERROR;
  }
  for (size_t i = 0; i < this->Size(); ++i) {
    auto tensor_ptr = new Tensor(this->data_type_, this->tensor_shape_[i]);
    if (this->data_type_ != kTypeUnknown) {
      tensor_ptr->MallocData();
    }
    this->tensors_->values_.push_back(tensor_ptr);
  }
  return RET_OK;
}

int TensorList::FreeData() {
  if (this->tensors_ == nullptr) {
    return RET_OK;
  }
  for (size_t i = 0; i < this->Size(); ++i) {
    if (this->tensors_->values_[i] != nullptr) {
      delete this->tensors_->values_[i];
      this->tensors_->values_[i] = nullptr;
    }
  }
  delete this->tensors_;
  this->tensors_ = nullptr;
  return RET_OK;
}

int TensorList::SetDataIndex(int index, Tensor *value) {
  // your only can use this fun to modify data value and corresponding tensor_shape
  if (index < 0 || index > (this->elementsNum_ - 1)) {
    MS_LOG(ERROR) << "index:" << index << " must in [0, " << this->elementsNum_ - 1 << "]!";
    return RET_ERROR;
  }
  auto dst_tensor = this->tensors_->values_[index];
  if (dst_tensor != nullptr) {  // free original tensor data
    delete dst_tensor;
  }
  dst_tensor = new Tensor;
  *dst_tensor = *value;
  this->tensor_shape_[index] = value->shape();  // modift shape
  return RET_OK;
}

Tensor const *TensorList::GetDataIndex(int index) {  // return can not modify tensor ptr
  if (index < 0 || index > static_cast<int>(this->Size() - 1)) {
    MS_LOG(ERROR) << "index:" << index << " must in [0, " << this->Size() - 1 << "]!";
    return nullptr;
  }
  return this->tensors_->values_[index];
}

void *TensorList::GetTensorMutableData(int index) {  // return tensor data_ ptr
  if (index < 0 || index > static_cast<int>(this->Size() - 1)) {
    MS_LOG(ERROR) << "index:" << index << " must in [0, " << this->Size() - 1 << "]!";
    return nullptr;
  }
  return this->tensors_->values_[index]->MutableData();
}

size_t TensorList::Size() const { return this->elementsNum_; }
}  // namespace lite
}  // namespace mindspore
