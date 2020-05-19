/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "ir/tensor_base.h"

#include <functional>
#include <numeric>
#include <vector>
#include <sstream>
#include <string>


namespace mindspore {
namespace tensor {
// TensorBase has default type_id_ which is TypeId::kTypeUnknown.
TensorBase::TensorBase() : data_type_(TypeId::kTypeUnknown) {}

TensorBase::TensorBase(const TypeId data_type, const std::vector<int> &shape) : data_type_(data_type), shape_(shape) {}

TensorBase::TensorBase(const TensorBase &tensor_base)
    : Value(tensor_base), data_type_(tensor_base.data_type()), shape_(tensor_base.shape()) {}

TensorBase &TensorBase::operator=(const TensorBase &tensor_base) {
  if (&tensor_base == this) {
    return *this;
  }

  data_type_ = tensor_base.data_type();
  shape_ = tensor_base.shape();
  return *this;
}

bool TensorBase::operator==(const TensorBase &tensor_base) const {
  return data_type_ == tensor_base.data_type() && shape_ == tensor_base.shape();
}

// Get the size of a given dimension by its index number.
// The given index number should be in [0, shape_.size()).
// param index Dimension index number.
// return The size of the dimension if succeed, or -1 if failed.
int TensorBase::DimensionSize(const size_t index) const {
  int dim_size = -1;
  if (index < shape_.size()) {
    dim_size = shape_[index];
  } else {
    MS_LOG(ERROR) << "Dimension index is wrong: " << index;
  }
  return dim_size;
}

int TensorBase::ElementsNum() const {
  return std::accumulate(shape_.begin(), shape_.end(), 1LL, std::multiplies<int>());
}

TypePtr TensorBase::Dtype() const { return TypeIdToType(data_type_); }

TypePtr TensorBase::SetDtype(const TypePtr type_ptr) {
  if (type_ptr == nullptr) {
    MS_LOG(ERROR) << "Dtype to be set is nullptr.";
    return nullptr;
  }
  (void)set_data_type(type_ptr->type_id());
  return type_ptr;
}

std::string TensorBase::ToString() const {
  std::ostringstream buf;
  buf << "TensorBase shape:[" << shape() << "]";
  return buf.str();
}

std::string TensorBase::DumpText() const {
  std::ostringstream oss;
  oss << type_name() << "(" << SizeToInt(data_type_) << ")[";
  for (size_t i = 0; i < shape_.size(); ++i) {
    oss << (i > 0 ? ", " : "") << shape_[i];
  }
  oss << "]";
  return oss.str();
}

TensorMinnie &TensorMinnie::operator=(const TensorMinnie &tensor) {
  if (&tensor == this) {
    return *this;
  }
  this->tensor_addr_ = tensor.tensor_addr();
  this->tensor_size_ = tensor.tensor_size();
  return *this;
}

bool TensorMinnie::operator==(const TensorMinnie &tensor) {
  return tensor_addr_ == tensor.tensor_addr() && tensor_size_ == tensor.tensor_size();
}

}  // namespace tensor
}  // namespace mindspore
