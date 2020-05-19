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

#ifndef MINDSPORE_CCSRC_IR_TENSOR_BASE_H_
#define MINDSPORE_CCSRC_IR_TENSOR_BASE_H_

#include <utility>
#include <vector>
#include <memory>
#include <string>

#include "ir/base.h"
#include "ir/dtype.h"
#include "utils/convert_utils.h"
#include "utils/hashing.h"

namespace mindspore {
namespace tensor {

// brief base data of Tensor
//
// Includes the base information of a tensor, such as data type, shape
// and so on. But it does not contain values of a tensor.
class TensorBase : public Value {
 public:
  // Construction
  TensorBase();

  // brief Constructs a meta tensor of a tensor having data_type data and shape.
  //
  // The constructed TensorBase is not a Tensor, but it has the data type and shape
  // information of a Tensor. The following codes will create a 2x3 float
  // param data_type The data type of the tensor.
  // param shape The shape of the tensor.
  TensorBase(const TypeId data_type, const std::vector<int> &shape);

  // brief Constructs a TensorBase object from an existing TensorBase instance.
  //
  // The constructed TensorBase object will have the same data type and shape as the
  // meta_tensor.
  //
  // param meta_tensor An existing TensorBase object.
  TensorBase(const TensorBase &tensor_base);
  ~TensorBase() override = default;
  MS_DECLARE_PARENT(TensorBase, Value)

  // brief Overloads operator = for TensorBase.
  //
  // The constructed TensorBase object has the same type and shape with meta_tensor.
  //
  // param meta_tensor An existing TensorBase object.
  virtual TensorBase &operator=(const TensorBase &meta_tensor);

  // brief Compares two TensorBase objects.
  //
  // The constructed TensorBase object has the same type and shape with meta_tensor.
  //
  // param meta_tensor The TensorBase object to be compared.
  // return true: If having same type and shape, return true, or return false.
  virtual bool operator==(const TensorBase &meta_tensor) const;

  // brief Returns the data type of the tensor in its TensorBase.
  //
  // All the types are defined in "ir/dtype.h".
  TypePtr Dtype() const;
  TypeId data_type() const { return data_type_; }
  std::string ToString() const override;
  std::string DumpText() const override;
  // brief Sets the data type of a tensor in its TensorBase.
  //
  // param data_type The data type of the tensor to be set.
  virtual TypeId set_data_type(const TypeId data_type) {
    data_type_ = data_type;
    return data_type_;
  }
  virtual TypePtr SetDtype(const TypePtr type_ptr);
  // brief Get tensor's shape.
  //
  // The shape of a tensor is stored in a vector<int>. Each
  // element of the vector represents the size of a dimension of the tensor.
  // The order of each element in the vector is as same as the the dimension's
  // order it represents.
  //
  // return A const vector<int> which represents the shape of the tensor.
  std::vector<int> shape() const { return shape_; }

  // brief Sets the shape of a tensor.
  //
  // The shape of a tensor is stored in a vector<int>. Each
  // element of the vector represents the size of a dimension of the tensor.
  // The order of each element in the vector is as same as the the dimension's
  // order it represents.
  //
  // param shape The shape of the tensor.
  // return The shape's size.
  size_t set_shape(const std::vector<int> &shape) {
    this->shape_ = shape;
    return shape_.size();
  }

  // Get the size of a given dimension by its index number.
  int DimensionSize(size_t index) const;

  // Get total number of elements in a tensor.
  int ElementsNum() const;

  std::size_t hash() const override {
    std::size_t hash_value = std::hash<int>{}(SizeToInt(data_type_));
    hash_value = hash_combine(hash_value, std::hash<size_t>{}(shape_.size()));
    // hash all elements may costly, so only take at most 4 elements into account based on
    // some experiments.
    for (size_t i = 0; (i < shape_.size()) && (i < 4); ++i) {
      hash_value = hash_combine(hash_value, (std::hash<int>{}(shape_[i])));
    }
    return hash_value;
  }
  bool operator==(const Value &other) const override {
    if (other.isa<TensorBase>()) {
      auto other_ = static_cast<const TensorBase &>(other);
      return *this == other_;
    } else {
      return false;
    }
  }

 protected:
  // brief Data type of the tensor.
  //
  // All support data type is in Number Types of [TypeId],
  // including [kNumberTypeBool], [kNumberTypeInt],
  // [kNumberTypeUInt32], [kNumberTypeFloat32] and [kNumberTypeFloat64].
  TypeId data_type_;

  // brief Shape of the tensor.
  //
  // A std::vector<int> container is used to store the shape of a tensor.
  // Each element of the vector represents the size of a dimension of the tensor.
  // The order of each element in the vector is as same as the the dimension's
  // order it represents. If the dimension size is not set, its value will be -1.
  std::vector<int> shape_;
};

using TensorBasePtr = std::shared_ptr<TensorBase>;

// definition of Tensor Minnie
class TensorMinnie : public TensorBase {
 public:
  TensorMinnie() : TensorBase() {}
  ~TensorMinnie() override = default;
  MS_DECLARE_PARENT(TensorMinnie, TensorBase)

  // brief Overloads operator = for TensorMinnie.
  //
  // The constructed TensorMinnie object has the same type and shape with tensor_base.
  //
  // param meta_tensor An existing TensorMinnie object.
  virtual TensorMinnie &operator=(const TensorMinnie &tensor);

  // brief Compares two TensorMinnie objects.
  //
  // The constructed TensorMinnie object has the same type and shape with tensor_base.
  //
  // param meta_tensor The TensorMinnie object to be compared.
  // return true: If having same type and shape, return true, or return false.
  virtual bool operator==(const TensorMinnie &tensor);

  // brief Get the tensor's size for C++
  //
  // return size_t
  size_t tensor_size() const { return tensor_size_; }

  // brief Set Tensor data size for c++ type
  void set_tensor_size(size_t size) { tensor_size_ = size; }

  // brief Get Tensor data pointer for c++ type
  //
  // return The pointer to the object
  void *tensor_addr() const { return tensor_addr_; }

  // brief Set Tensor data pointer for c++ type
  void set_tensor_addr(void *addr) { tensor_addr_ = addr; }

 protected:
  // brief Data addr of the tensor.
  void *tensor_addr_;

  // brief Data size of the tensor.
  size_t tensor_size_;
};

using TensorMinniePtr = std::shared_ptr<TensorMinnie>;

}  // namespace tensor
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_IR_TENSOR_BASE_H_
