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
#ifndef MINDSPORE_CORE_UTILS_OP_ARG_BASE_UTILS_H_
#define MINDSPORE_CORE_UTILS_OP_ARG_BASE_UTILS_H_

#include <optional>
#include "abstract/abstract_value.h"
#include "ops/kernel/kernel_tensor.h"

namespace mindspore {
/// \brief Get value of a non-pointer type, such as scalar, std::string, std::vector.
///
/// \param[in] ob_base The OpArgBase where the method will get the value store.
/// \return The optional contain value if the ob_base has value, otherwise nullopt.
template <typename T>
std::optional<T> GetValue(const OpArgBase *ob_base) {
  if (ob_base->isa<KernelTensor>()) {
    auto kernel_tensor_ptr = ob_base->cast<KernelTensorPtr>();
    MS_EXCEPTION_IF_NULL(kernel_tensor_ptr);
    return kernel_tensor_ptr->GetValue<T>();
  } else if (ob_base->isa<AbstractBase>()) {
    auto abs_ptr = ob_base->cast<AbstractBasePtr>();
    MS_EXCEPTION_IF_NULL(abs_ptr);
    ValuePtr value = ob_base->BuildValue();
    MS_EXCEPTION_IF_NULL(value);
    return mindspore::GetValue<T>(value);
  }
  return std::nullopt;
}

/// \brief Get the value for pointer type, such as the pointer pointing the data of a Tensor store in value.
///
/// \param[in] ob_base The OpArgBase where the method will get the value store.
/// \return The optional contain value if the ob_base has value, otherwise nullopt.
template <typename T, typename std::enable_if<std::is_pointer_v<T>>::type * = nullptr>
std::optional<T> GetValue(const OpArgBase *ob_base) {
  if (ob_base->isa<KernelTensor>()) {
    auto kernel_tensor_ptr = ob_base->cast<KernelTensorPtr>();
    MS_EXCEPTION_IF_NULL(kernel_tensor_ptr);
    return kernel_tensor_ptr->GetValue<T>();
  } else if (ob_base->isa<AbstractBase>()) {
    auto abs_ptr = ob_base->cast<AbstractBasePtr>();
    MS_EXCEPTION_IF_NULL(abs_ptr);
    ValuePtr value = ob_base->BuildValue();
    MS_EXCEPTION_IF_NULL(value);
    if (value->isa<tensor::Tensor>()) {
      return reinterpret_cast<T>(value->cast<tensor::TensorPtr>()->data_c());
    }
  }
  return std::nullopt;
}
}  // namespace mindspore
#endif  // MINDSPORE_CORE_UTILS_OP_ARG_BASE_UTILS_H_
