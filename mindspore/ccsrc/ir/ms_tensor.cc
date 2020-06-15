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
#include "ir/tensor.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace tensor {
MSTensor::MSTensor() { this->tensor_impl_ = std::make_shared<Tensor>(); }

MSTensor::MSTensor(TypeId data_type, const std::vector<int> &shape) {
  this->tensor_impl_ = std::make_shared<Tensor>(data_type, shape);
}

MSTensor::MSTensor(const MSTensor &ms_tensor) {
  MS_ASSERT(ms_tensor.tensor_impl_ != nullptr);
  this->tensor_impl_ = ms_tensor.tensor_impl_;
}
MSTensor::MSTensor(std::shared_ptr<Tensor> tensor_impl) { this->tensor_impl_ = tensor_impl; }

MSTensor &MSTensor::operator=(const MSTensor &ms_tensor) {
  this->tensor_impl_ = ms_tensor.tensor_impl_;
  return *this;
}

bool MSTensor::operator==(const MSTensor &ms_tensor) const {
  MS_ASSERT(this->tensor_impl_ != nullptr);
  return *(this->tensor_impl_) == *(ms_tensor.tensor_impl_);
}

TypeId MSTensor::data_type() const {
  MS_ASSERT(this->tensor_impl_ != nullptr);
  return this->tensor_impl_->data_type();
}

TypeId MSTensor::set_data_type(const TypeId data_type) {
  MS_ASSERT(this->tensor_impl_ != nullptr);
  return this->tensor_impl_->set_data_type(data_type);
}

std::vector<int> MSTensor::shape() const {
  MS_ASSERT(this->tensor_impl_ != nullptr);
  return this->tensor_impl_->shape();
}

size_t MSTensor::set_shape(const std::vector<int> &shape) {
  MS_ASSERT(this->tensor_impl_ != nullptr);
  return this->tensor_impl_->set_shape(shape);
}

int MSTensor::DimensionSize(size_t index) const {
  MS_ASSERT(this->tensor_impl_ != nullptr);
  return this->tensor_impl_->DimensionSize(index);
}

int MSTensor::ElementsNum() const {
  MS_ASSERT(this->tensor_impl_ != nullptr);
  return this->tensor_impl_->ElementsNum();
}

std::size_t MSTensor::hash() const {
  MS_ASSERT(this->tensor_impl_ != nullptr);
  return this->tensor_impl_->hash();
}

bool MSTensor::operator==(const Value &other) const {
  MS_ASSERT(this->tensor_impl_ != nullptr);
  return *(this->tensor_impl_) == other;
}

std::shared_ptr<Tensor> MSTensor::tensor_impl() { return this->tensor_impl_; }

void *MSTensor::MutableData() const {
  MS_ASSERT(this->tensor_impl_ != nullptr);
#ifndef MINNIE_ON_DEVICE
  return this->tensor_impl_->data_c(true);
#else
  return this->tensor_impl_->data();
#endif
}

size_t MSTensor::Size() const {
#ifndef MINNIE_ON_DEVICE
  return this->tensor_impl_->data().nbytes();
#else
  return this->tensor_impl_->Size();
#endif
}
}  // namespace tensor
}  // namespace mindspore
