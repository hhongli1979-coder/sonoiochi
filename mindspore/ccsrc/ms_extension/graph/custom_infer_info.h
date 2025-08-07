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

#ifndef MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_CUSTOM_INFER_INFO_H_
#define MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_CUSTOM_INFER_INFO_H_

#include <vector>
#include <memory>
#include <string>
#include "ops/infer_info/abstract_infer_info_adapter.h"
#include "ms_extension/common/visible.h"

namespace ms {
using namespace mindspore;
using namespace mindspore::ops;
class CustomInferInfo;
using CustomInferInfoPtr = std::shared_ptr<CustomInferInfo>;
using CustomInferInfoPtrList = std::vector<CustomInferInfoPtr>;

/**
 * @brief [API] A unique-owning, value-semantic wrapper around InferInfo.
 *
 * CustomInferInfo owns exactly one InferInfo instance and exposes **all**
 * InferInfo public APIs via inline forwarding.  It is non-copyable but
 * movable, ensuring exclusive ownership throughout its lifetime.
 */
class EXTENSION_API CustomInferInfo {
 public:
  /**
   * @brief [API] Constructs an empty wrapper.
   *
   * The resulting object does **not** own an InferInfo instance.
   * Any attempt to access wrapped APIs except operator bool() will
   * raise an exception.
   */
  CustomInferInfo() noexcept = default;

  /**
   * @brief [API] Constructs a wrapper that takes exclusive ownership of an
   * InferInfo instance.
   *
   * @param impl A non-null std::unique_ptr<InferInfo>.  After construction,
   *             *this becomes the sole owner of the instance.
   */
  explicit CustomInferInfo(InferInfoPtr &impl);

  CustomInferInfo(const CustomInferInfo &) = delete;
  CustomInferInfo &operator=(const CustomInferInfo &) = delete;
  CustomInferInfo(CustomInferInfo &&) noexcept = default;
  CustomInferInfo &operator=(CustomInferInfo &&) noexcept = default;
  ~CustomInferInfo() = default;

  /**
   * @brief [API] Checks whether this wrapper currently owns a valid InferInfo.
   * @return True if the wrapper owns an instance, false otherwise.
   */
  explicit operator bool() const noexcept { return static_cast<bool>(impl_); }

  /**
   * @brief [API] Returns the concrete or symbolic shape of the tensor.
   * @return A ShapeVector describing each dimension (possibly symbolic).
   */
  ShapeVector GetShape() const;

  /**
   * @brief [API] Determines whether any dimension is symbolic or unknown.
   * @return True if the shape contains at least one dynamic dimension.
   */
  bool IsDynamic() const;

  /**
   * @brief [API] Determines whether the rank itself is unknown.
   * @return True when the rank is dynamic.
   */
  bool IsDynamicRank() const;

  /**
   * @brief [API] Returns the element data type of the tensor.
   * @return The TypeId enumeration value representing the type.
   */
  TypeId GetType() const;

  /**
   * @brief [API] Attempts to extract the scalar value cast to type T.
   *
   * @tparam T The desired C++ scalar type.
   * @return std::optional<T> containing the value on success, std::nullopt
   *         if the underlying object is not a scalar or cannot be cast.
   */
  template <typename T>
  std::optional<T> GetScalarValue() const {
    MS_EXCEPTION_IF_NULL(impl_);
    return impl_->GetScalarValue<T>();
  }

  /**
   * @brief [API] Extracts the scalar value cast to type T, with runtime check.
   *
   * @tparam T The desired C++ scalar type.
   * @return The extracted scalar value.
   * @exception Throws if extraction fails.
   */
  template <typename T>
  T GetScalarValueWithCheck() const {
    MS_EXCEPTION_IF_NULL(impl_);
    return impl_->GetScalarValueWithCheck<T>();
  }

  /**
   * @brief [API] Attempts to extract the array value with element type T.
   *
   * @tparam T The desired C++ element type.
   * @return std::optional<ArrayValue<T>> containing the array on success,
   *         std::nullopt otherwise.
   */
  template <typename T>
  std::optional<ArrayValue<T>> GetArrayValue() const {
    MS_EXCEPTION_IF_NULL(impl_);
    return impl_->GetArrayValue<T>();
  }

  /**
   * @brief [API] Checks whether the wrapped object represents Python None.
   * @return True if the object is None.
   */
  bool IsNone() const;

  /**
   * @brief [API] Checks whether the object is a tuple or list sequence.
   * @return True if the object is a sequence.
   */
  bool IsSequence() const;

  /**
   * @brief [API] Checks whether the sequence has dynamic length.
   * @return True if the sequence length is unknown.
   */
  bool IsDynamicSequence() const;

  /**
   * @brief [API] Returns the elements of the sequence.
   * @return A vector of InferInfoPtr, each owning one element.
   */
  std::vector<InferInfoPtr> GetSequenceElements() const;

  /**
   * @brief [API] Returns a single representative element for dynamic sequences.
   * @return An InferInfoPtr owning the representative element.
   */
  InferInfoPtr GetDynamicSequenceElement() const;

  /**
   * @brief [API] Returns a human-readable debug string describing the object.
   * @return A std::string containing debug information.
   */
  std::string DebugInfo() const;

  /**
   * @brief [API] Provides direct pointer access to the owned InferInfo.
   * @return A raw pointer to the owned instance (may be nullptr).
   */
  InferInfo *operator->() const noexcept { return impl_.get(); }

  /**
   * @brief [API] Provides direct reference access to the owned InferInfo.
   * @return A reference to the owned instance.
   * @exception Throws if the wrapper is empty.
   */
  InferInfo &operator*() const {
    MS_EXCEPTION_IF_NULL(impl_);
    return *impl_;
  }

 private:
  InferInfoPtr impl_;  ///< Unique owner of the underlying InferInfo
};
}  // namespace ms
#endif  //  MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_CUSTOM_INFER_INFO_H_
