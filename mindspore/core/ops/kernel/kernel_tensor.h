/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CORE_OPS_KERNEL_KERNEL_TENSOR_H_
#define MINDSPORE_CORE_OPS_KERNEL_KERNEL_TENSOR_H_

#include <string>
#include <vector>
#include <memory>
#include <utility>
#include <optional>
#include <type_traits>
#include "abstract/dshape.h"
#include "base/base.h"
#include "mindapi/base/type_id.h"
#include "mindapi/base/shape_vector.h"
#include "mindapi/base/format.h"
#include "mindapi/ir/common.h"
#include "ir/value.h"
#include "ir/dtype/empty.h"
#include "base/op_arg_base.h"

namespace mindspore {
/// \brief A template class used to detect whether it is a valid container.
template <typename T>
struct ValidContainerChecker : std::false_type {};

/// \brief A ValidContainerChecker's specialization to detect whether the type is std::vector.
template <typename... Args>
struct ValidContainerChecker<std::vector<Args...>> : std::true_type {};

/// \brief A ValidContainerChecker's specialization to detect whether the type is std::string.
template <>
struct ValidContainerChecker<std::string> : std::true_type {};

/// \brief A wrapper used to check the types std::string and std::vector.
template <typename T>
struct IsValidContainer {
  static constexpr bool value = ValidContainerChecker<std::decay_t<T>>::value;
};

/// \brief KernelTensor is used to express input and output parameters of kernels.
/// KernelTensor is a generalized Tensor semantics, which can represent not only Tensor, but also the meta-information
/// of Scalar, Tuple, List and other data structures. It saves the shape, type, value and format information required by
/// operators Infer and Launch, and provides related Get/Set interfaces.
class MS_CORE_API KernelTensor : public OpArgBase {
 public:
  /// \brief Default constructor of KernelTensor.
  KernelTensor() = default;

  /// \brief Constructor of KernelTensor by shape, type, value.
  ///
  /// \param[in] shape_vector The flatten shape vector.
  /// \param[in] type The object type of the KernelTensor.
  /// \param[in] dtype The data type of element of the KernelTensor.
  /// \param[in] value The host value pointer.
  /// \param[in] dynamic_len The flag determines whether the KernelTensor maintains a dynamic length sequence.
  KernelTensor(const ShapeVector &shape_vector, const TypePtr &type, const TypePtr &dtype,
               const ValuePtr &value = nullptr, bool dynamic_len = false)
      : shape_vector_(shape_vector), value_(value), dynamic_len_(dynamic_len) {
    if (type) {
      type_ = type;
      type_id_ = type_->type_id();
    }
    if (dtype) {
      dtype_ = dtype;
      dtype_id_ = dtype_->type_id();
    }
  }

  /// \brief Constructor of KernelTensor by shape, type, value.
  ///
  /// \param[in] shape_vector The flatten shape vector which is rvalue reference.
  /// \param[in] type The object type of the KernelTensor.
  /// \param[in] dtype The data type of element of the KernelTensor.
  /// \param[in] value The host value pointer.
  /// \param[in] dynamic_len The flag determines whether the KernelTensor maintains a dynamic length sequence.
  KernelTensor(ShapeVector &&shape_vector, const TypePtr &type, const TypePtr &dtype, const ValuePtr &value = nullptr,
               bool dynamic_len = false)
      : shape_vector_(std::move(shape_vector)), value_(value), dynamic_len_(dynamic_len) {
    if (type) {
      type_ = type;
      type_id_ = type_->type_id();
    }
    if (dtype) {
      dtype_ = dtype;
      dtype_id_ = dtype_->type_id();
    }
  }

  /// \brief Default destructor of KernelTensor.
  ~KernelTensor() = default;

  /// \brief Get the flatten shape vector for Tensor/Sequence.
  ///
  /// \return The flatten shape vector.
  const ShapeVector &shape_vector() const override { return shape_vector_; }

  /// \brief Set the flatten shape vector for Tensor/Sequence.
  ///
  /// \param[in] shape_vector The flatten shape vector to be set.
  void set_shape_vector(const ShapeVector &shape_vector) { shape_vector_ = shape_vector; }

  /// \brief Set the flatten shape vector for Tensor/Sequence.
  ///
  /// \param[in] shape_vector The flatten shape vector to be set, which is rvalue to be moved.
  void set_shape_vector(ShapeVector &&shape_vector) { shape_vector_ = std::move(shape_vector); }

  /// \brief Get the object type of the KernelTensor.
  ///
  /// \return The object type.
  TypePtr type() const override { return type_; }

  /// \brief Set the type for the KernelTensor.
  ///
  /// \param[in] type The type of KernelTensor to be set.
  void set_type(const TypePtr &type) override { type_ = type; }

  /// \brief Get the object enum type id of the KernelTensor.
  ///
  /// \return The object enum type id.
  TypeId type_id() const { return type_id_; }

  /// \brief Set the object enum type id of the KernelTensor.
  ///
  /// \param[in] type_id The object enum type id of KernelTensor to be set.
  void set_type_id(TypeId type_id) const { return type_id_ = type_id; }

  /// \brief Get the data type of the KernelTensor.
  ///
  /// \return The data type.
  TypePtr dtype() const { return dtype_; }

  /// \brief Set the data type for the KernelTensor.
  ///
  /// \param[in] dtype The data type of KernelTensor to be set.
  void set_dtype(const TypePtr &dtype) { dtype_ = dtype; }

  /// \brief Get the data enum type id of the KernelTensor.
  ///
  /// \return The data enum type id.
  TypeId dtype_id() const { return dtype_id_; }

  /// \brief Set the data enum type id of the KernelTensor.
  ///
  /// \param[in] dtype_id The data enum type id of KernelTensor to be set.
  void set_dtype_id(TypeId dtype_id) const { return dtype_id_ = dtype_id; }

  /// \brief Get the scalar value store in KernelTensor if exists.
  ///
  /// \return The optional contain value if the KernelTensor has value, otherwise nullopt.
  template <typename T, typename std::enable_if<std::is_scalar<std::decay_t<T>>::value>::type * = nullptr>
  std::optional<T> GetValue() {
    if (value_ && !value_->isa<ValueAny>()) {
      return mindspore::GetValue<T>(value_);
    }
    if (host_data_.empty() && device_ptr_ == nullptr) {
      return std::nullopt;
    }
    return *reinterpret_cast<T *>(host_data_.data());
  }

  /// \brief Get the std::vector/std::string value store in KernelTensor if exists.
  ///
  /// \return The optional contain value if the KernelTensor has value, otherwise nullopt.
  template <typename T, typename std::enable_if<IsValidContainer<T>::value>::type * = nullptr>
  std::optional<T> GetValue() {
    if (value_ && !value_->isa<ValueAny>()) {
      return mindspore::GetValue<T>(value_);
    }
    if (host_data_.empty() && device_ptr_ == nullptr) {
      return std::nullopt;
    }
    typename T::value_type *data = reinterpret_cast<typename T::value_type *>(host_data_.data());
    size_t type_in_byte = GetTypeByte(dtype_);
    if (type_in_byte == 0) {
      // For kTypeNone or kTypeAny, return empty value.
      return std::nullopt;
    }

    return T(data, data + size_ / type_in_byte);
  }

  /// \brief Get the value for pointer type, such as the pointer pointing the data of a Tensor store in value.
  ///
  /// \return The optional contain value if the KernelTensor has value, otherwise nullopt.
  template <typename T, typename std::enable_if<std::is_pointer_v<T>>::type * = nullptr>
  std::optional<T> GetValue() {
    if (value_ && value_->isa<tensor::Tensor>()) {
      return reinterpret_cast<T>(value_->cast<tensor::TensorPtr>()->data_c());
    }
    return std::nullopt;
  }

  /// \brief Get the value for type which is not scalar, std::vector, std::string and pointer type store in KernelTensor
  /// if exists.
  ///
  /// \return The optional contain value if the KernelTensor has value, otherwise nullopt.
  template <typename T, typename std::enable_if<!IsValidContainer<T>::value &&
                                                !std::is_scalar<std::decay_t<T>>::value>::type * = nullptr>
  std::optional<T> GetValue() {
    if (value_ && !value_->isa<ValueAny>()) {
      return mindspore::GetValue<T>(value_);
    }
    return std::nullopt;
  }

  /// \brief Get the data format.
  ///
  /// \return The data format.
  mindspore::Format format() const { return format_; }

  /// \brief Set the data format.
  ///
  /// \param format The data format to be set.
  void set_format(mindspore::Format format) { format_ = format; }

  /// \brief Get whether the KernelTensor represents a dynamic length sequence.
  ///
  /// \return True if the KernelTensor represents a dynamic length sequence, otherwise False.
  bool dynamic_len() const { return dynamic_len_; }

  /// \brief Get pointer to the device side that corresponds to KernelTensor, used in runtime.
  ///
  /// \return The pointer to the device side.
  void *device_ptr() const { return device_ptr_; }

  /// \brief Set pointer to the device side that corresponds to KernelTensor, used in runtime.
  ///
  /// \param[in] ptr The pointer to the device side.
  void set_device_ptr(void *ptr) { device_ptr_ = ptr; }

  /// \brief Get the memory size in byte of the KernelTensor.
  ///
  /// \return the memory size in byte of the KernelTensor.
  size_t size() const { return size_; }

  /// \brief Set the memory size in byte of the KernelTensor.
  ///
  /// \param[in] size The memory size in byte of the KernelTensor..
  void set_size(size_t size) { size_ = size; }

 private:
  // The flatten shape vector for Tensor/Tuple/List.
  // If it is a Tuple or List, the elements in it must have the same type and shape.
  // The shape of Tuple and List is element number + element shape.
  ShapeVector shape_vector_{};

  // The object type of the KernelTensor.
  TypePtr type_{kTypeNone};
  // The object enum type id of the KernelTensor.
  TypeId type_id_{kTypeUnknown};

  // The data type of the KernelTensor.
  TypePtr dtype_{kTypeNone};
  // The data enum type id of the KernelTensor.
  TypeId dtype_id_{kTypeUnknown};

  // Record the value in host.
  ValuePtr value_{nullptr};

  // The data format of the KernelTensor.
  mindspore::Format format_{Format::DEFAULT_FORMAT};

  // Used to record whether the KernelTensor represents a dynamic length sequence.
  bool dynamic_len_{false};

  // The buffer used to store the content which is copied from device side.
  std::vector<uint8_t> host_data_;

  // The pointer to the device side that corresponds to KernelTensor, used in runtime.
  void *device_ptr_{nullptr};

  // The memory size in byte of the KernelTensor.
  size_t size_{0};
};

using KernelTensorPtr = std::shared_ptr<KernelTensor>;
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_KERNEL_KERNEL_TENSOR_H_
