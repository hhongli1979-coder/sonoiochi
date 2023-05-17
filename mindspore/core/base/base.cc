/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "base/base.h"

namespace mindspore {
inline Base::Base(const Base &other) : std::enable_shared_from_this<Base>(other) {}

inline bool Base::operator==(const Base &rhs) {
  if (this == &rhs) {
    return true;
  }
  return false;
}

inline Base &Base::operator=(const Base &other) {
  if (this == &other) {
    return *this;
  }
  user_data_ = other.user_data_;
  return *this;
}

inline std::size_t Base::hash() const { return tid(); }

inline std::string Base::ToString() const { return type_name(); }

inline void Base::dump() const { std::cout << ToString() << std::endl; }

inline std::string Base::DumpText() const { return ToString(); }

inline bool Base::IsFromTypeId(uint32_t tid) const { return Base::IsDerivedFrom(tid); }

inline bool Base::IsSameTypeId(uint32_t tid) const { return tid == Base::kTypeId; }

inline std::string Base::type_name() const { return "Base"; }

inline uint32_t Base::tid() const { return Base::kTypeId; }

inline bool Base::IsDerivedFrom(uint32_t tid) { return tid == Base::kTypeId; }

template <typename T,
          typename std::enable_if<!is_shared_ptr<T>::value && std::is_base_of<Base, T>::value, T>::type * = nullptr>
inline bool Base::isa() const {
  if constexpr (std::is_final<T>::value) {
    return this->IsSameTypeId(T::kTypeId);
  } else {
    return this->IsFromTypeId(T::kTypeId);
  }
}

template <typename T, typename U = typename std::enable_if<is_shared_ptr<T>::value, typename T::element_type>::type>
inline T Base::cast() {
  if (isa<U>()) {
    return std::static_pointer_cast<U>(shared_from_this());
  }
  return nullptr;
}

template <typename T, typename U = typename std::enable_if<std::is_base_of<Base, T>::value>::type>
inline T *Base::cast_ptr() {
  if (isa<T>()) {
    return static_cast<T *>(this);
  }
  return nullptr;
}

template <typename T>
inline void Base::set_user_data(const std::string &key, const std::shared_ptr<T> &value) {
  user_data_.set<T>(key, value);
}

template <typename T>
inline std::shared_ptr<T> Base::user_data(const std::string &key) const {
  return user_data_.get<T>(key);
}

inline bool Base::has_user_data(const std::string &key) const { return user_data_.has(key); }

inline void Base::CloneUserData(const std::shared_ptr<Base> &other) { user_data_ = other->user_data_; }

inline void Base::CloneUserData(const UserData &other) { user_data_ = other; }

inline const UserData &Base::GetUserData() const { return user_data_; }

template <typename Derived>
inline std::shared_ptr<Derived> Base::shared_from_base() {
  return std::static_pointer_cast<Derived>(shared_from_this());
}

template <typename T, typename U>
inline T *cast(U *source) {
  if (source != nullptr && source->template isa<T>()) {
    return static_cast<T *>(source);
  }
  return nullptr;
}

template <
  typename T, typename U,
  typename std::enable_if<std::is_base_of<Base, T>::value && std::is_base_of<Base, U>::value, T>::type * = nullptr>
inline std::shared_ptr<T> dyn_cast(const std::shared_ptr<U> &r) {
  if (r != nullptr && r->template isa<T>()) {
    return std::static_pointer_cast<T>(r);
  }
  return std::shared_ptr<T>();
}

template <
  typename T, typename U,
  typename std::enable_if<std::is_base_of<Base, T>::value && std::is_base_of<Base, U>::value, T>::type * = nullptr>
inline T *dyn_cast_ptr(const std::shared_ptr<U> &r) {
  if (r != nullptr && r->template isa<T>()) {
    return static_cast<T *>(r.get());
  }
  return nullptr;
}
}  // namespace mindspore
