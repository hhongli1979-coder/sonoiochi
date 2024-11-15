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

#ifndef MINDSPORE_CCSRC_KERNEL_CUSTOM_TENSOR_H_
#define MINDSPORE_CCSRC_KERNEL_CUSTOM_TENSOR_H_

#include <memory>
#include "mindapi/base/shape_vector.h"
#include "mindapi/base/type_id.h"
#include "mindapi/base/macros.h"  // todo, move BACKEND_API to another file

namespace mindspore::tensor {
class Tensor;
}  // namespace mindspore::tensor

namespace mindspore::custom {
/// \brief Tensor represents a multi-dimensional array of elements.
class BACKEND_API Tensor {
 public:
  explicit Tensor(const std::shared_ptr<mindspore::tensor::Tensor> &impl);

  std::shared_ptr<mindspore::tensor::Tensor> impl() const { return impl_; }

  static Tensor Empty(TypeId dtype, const ShapeVector &shape);

  /// \brief Get the shape of the tensor.
  /// The shape of a tensor is stored in a vector<int64_t>. Each element of the
  /// vector represents the size of a dimension of the tensor. The order of each
  /// element in the vector is the same as the the dimension's order it represents.
  ///
  /// \return A vector<int64_t> which represents the shape of the tensor.
  const ShapeVector &shape() const;

  /// \brief Set the shape of tensor.
  ///
  /// \param[in] shape The shape to be set.
  void set_shape(const ShapeVector &shape);

  /// \brief Get the data type of the tensor.
  ///
  /// \return The data type of the tensor.
  TypeId data_type() const;

  /// \brief Set the data type of the tensor.
  ///
  /// \param[in] data_type The data type to be set.
  void set_data_type(const TypeId data_type);

  /// \brief Get The pointer to the underlying memory block for data storage.
  ///
  /// \return The pointer to the underlying data.
  const void *host_data() const;

  /// \brief Get The pointer to the underlying memory block for data storage.
  ///
  /// \return The pointer to the underlying data.
  void *host_data();

  /// \brief Get the mutable device address of data.
  ///
  /// \return The pointer to the device address.
  const void *device_data() const;

  /// \brief Get the mutable device address of data.
  ///
  /// \return The pointer to the device address.
  void *device_data();

  /// \brief Get tensor data size.
  ///
  /// \return The total number of elements in the tensor.
  size_t DataSize() const;

  /// \brief Get tensor data size in bytes.
  ///
  /// \return The total number of bytes for the tensor data.
  size_t Size() const;

 protected:
  std::shared_ptr<mindspore::tensor::Tensor> impl_;
};
}  // namespace mindspore::custom
#endif  // MINDSPORE_CCSRC_KERNEL_CUSTOM_TENSOR_H_
