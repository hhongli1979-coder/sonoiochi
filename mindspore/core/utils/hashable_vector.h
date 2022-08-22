/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_UTILS_HASHABLE_VECTOR_H_
#define MINDSPORE_CORE_UTILS_HASHABLE_VECTOR_H_

#include <vector>
#include <initializer_list>
#include "utils/hashing.h"

namespace mindspore {
//
// HashableVector extends std::vector with cached hash code.
//
template <typename T, typename Hash = std::hash<T>>
class HashableVector : public std::vector<T> {
 public:
  HashableVector() = default;
  ~HashableVector() = default;

  HashableVector(const HashableVector &other) = default;
  HashableVector(HashableVector &&other) = default;
  HashableVector(std::initializer_list<T> init_list) : std::vector<T>(init_list) {}

  explicit HashableVector(const std::vector<T> &other) : std::vector<T>(other) {}
  explicit HashableVector(std::vector<T> &&other) : std::vector<T>(std::move(other)) {}

  HashableVector(std::size_t count, const T &value) : std::vector<T>(count, value) {}

  template <class InputIt>
  HashableVector(InputIt first, InputIt last) : std::vector<T>(first, last) {}

  HashableVector &operator=(const HashableVector &other) {
    this->hash_ = other.hash_;
    this->std::vector<T>::operator=(other);
    return *this;
  }

  HashableVector &operator=(HashableVector &&other) {
    this->hash_ = other.hash_;
    this->std::vector<T>::operator=(std::move(other));
    return *this;
  }

  HashableVector &operator=(const std::vector<T> &other) {
    this->std::vector<T>::operator=(other);
    return *this;
  }

  HashableVector &operator=(std::vector<T> &&other) {
    this->std::vector<T>::operator=(std::move(other));
    return *this;
  }

  HashableVector &operator=(std::initializer_list<T> init_list) {
    this->std::vector<T>::operator=(init_list);
    return *this;
  }

  std::size_t hash() const noexcept {
    if (hash_ != 0) {
      return hash_;
    }
    std::size_t hash_value = this->size();
    for (const auto &e : *this) {
      hash_value = hash_combine(hash_value, Hash{}(e));
    }
    hash_ = hash_value;
    return hash_value;
  }

 private:
  // Cached hash code.
  mutable std::size_t hash_ = 0;
};
}  // namespace mindspore
#endif  // MINDSPORE_CORE_UTILS_HASHABLE_VECTOR_H_
