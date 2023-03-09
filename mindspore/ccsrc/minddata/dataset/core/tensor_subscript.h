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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_CORE_TENSOR_SUBSCRIPT_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_CORE_TENSOR_SUBSCRIPT_H_

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "mindspore/core/base/float16.h"
#include "minddata/dataset/core/data_type.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/util/log_adapter.h"

typedef float float32;
typedef double float64;

namespace mindspore {
namespace dataset {
class TensorSubscriptExp;

class TensorSubscript {
 public:
  friend class TensorSubscriptExp;

  TensorSubscript() = delete;

  ~TensorSubscript() = default;

  TensorSubscript(unsigned char *data_, const TensorShape &shape, const DataType &type, const int index) {
    if (data_ == nullptr) {
      MS_LOG(ERROR) << "Tensor is not allocated yet. The return of tensor subscript is meaningless.";
      return;
    }
    ptr_ = data_;
    shape_ = const_cast<TensorShape *>(&shape);
    type_ = DataType((DataType::Type)type);
    index_.push_back(index);
  }

  TensorSubscript(const TensorSubscript &tsub) {
    ptr_ = tsub.ptr_;
    shape_ = tsub.shape_;
    type_ = DataType(tsub.GetType());
    index_ = tsub.index_;
  }

  dsize_t calculate() const;

  /// operator implicit conversion
  template <typename T>
  operator T() const;

  DataType::Type GetType() const { return DataType::Type(type_); }

  /// data is not allocated yet
  bool isEmpty() const { return ptr_ == nullptr; }

  /// convert to float16
  float16 ToFloat16() const { return static_cast<float16>(static_cast<float>(*this)); }

  /// operator []
  TensorSubscript &operator[](const int index) {
    index_.push_back(index);
    return *this;
  }

  /// operator ==
  template <typename T>
  friend bool operator==(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend bool operator==(const T &value, const TensorSubscript &tsub);

  friend bool operator==(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  /// operator !=
  template <typename T>
  friend bool operator!=(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend bool operator!=(const T &value, const TensorSubscript &tsub);

  friend bool operator!=(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  friend bool operator!=(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator!=(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  /// operator <
  template <typename T>
  friend bool operator<(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend bool operator<(const T &value, const TensorSubscript &tsub);

  friend bool operator<(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  friend bool operator<(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator<(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  /// operator >
  template <typename T>
  friend bool operator>(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend bool operator>(const T &value, const TensorSubscript &tsub);

  friend bool operator>(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  friend bool operator>(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator>(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  /// operator <=
  template <typename T>
  friend bool operator<=(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend bool operator<=(const T &value, const TensorSubscript &tsub);

  friend bool operator<=(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  friend bool operator<=(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator<=(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  /// operator >=
  template <typename T>
  friend bool operator>=(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend bool operator>=(const T &value, const TensorSubscript &tsub);

  friend bool operator>=(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  friend bool operator>=(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator>=(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  /// operator =
  template <typename T>
  void operator=(const T &value);

  void operator=(const TensorSubscript &tsub);

  void operator=(const TensorSubscriptExp &tsubexp);

  /// operator <<
  friend std::ostream &operator<<(std::ostream &output, TensorSubscript &tsub);

  /// operator +
  template <typename T>
  friend TensorSubscriptExp operator+(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend TensorSubscriptExp operator+(const T &value, const TensorSubscript &tsub);

  friend TensorSubscriptExp operator+(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  friend TensorSubscriptExp &operator+(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator+(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  /// operator -
  template <typename T>
  friend TensorSubscriptExp operator-(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend TensorSubscriptExp operator-(const T &value, const TensorSubscript &tsub);

  friend TensorSubscriptExp operator-(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  friend TensorSubscriptExp &operator-(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator-(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  /// operator *
  template <typename T>
  friend TensorSubscriptExp operator*(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend TensorSubscriptExp operator*(const T &value, const TensorSubscript &tsub);

  friend TensorSubscriptExp operator*(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  friend TensorSubscriptExp &operator*(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator*(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  /// operator /
  template <typename T>
  friend TensorSubscriptExp operator/(const TensorSubscript &tsub, const T &value);

  template <typename T>
  friend TensorSubscriptExp operator/(const T &value, const TensorSubscript &tsub);

  friend TensorSubscriptExp operator/(const TensorSubscript &tsub1, const TensorSubscript &tsub2);

  friend TensorSubscriptExp &operator/(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator/(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

 protected:
  unsigned char *ptr_ = nullptr;
  TensorShape *shape_ = nullptr;
  DataType type_;
  std::vector<dsize_t> index_;
};

/// for arithmetical expression
class TensorSubscriptExp {
 public:
  friend class TensorSubscript;

  TensorSubscriptExp() = delete;

  TensorSubscriptExp(const TensorSubscriptExp &tsubexp);

  explicit TensorSubscriptExp(const TensorSubscript &tsub);

  ~TensorSubscriptExp() {
    if (ptr_ != nullptr) ptr_ = nullptr;
  }

  template <typename T>
  operator T() const;

  DataType::Type GetType() const { return DataType::Type(type_); }

  /// data is not allocated yet
  bool isEmpty() const { return ptr_ == nullptr; }

  /// convert to float16
  float16 ToFloat16() const { return static_cast<float16>(static_cast<float>(*this)); }

  /// operator ==
  template <typename T>
  friend bool operator==(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend bool operator==(const T &value, const TensorSubscriptExp &tsubexp);

  friend bool operator==(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator==(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend bool operator==(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

  /// operator !=
  template <typename T>
  friend bool operator!=(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend bool operator!=(const T &value, const TensorSubscriptExp &tsubexp);

  friend bool operator!=(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator!=(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend bool operator!=(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

  /// operator <
  template <typename T>
  friend bool operator<(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend bool operator<(const T &value, const TensorSubscriptExp &tsubexp);

  friend bool operator<(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator<(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend bool operator<(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

  /// operator >
  template <typename T>
  friend bool operator>(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend bool operator>(const T &value, const TensorSubscriptExp &tsubexp);

  friend bool operator>(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator>(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend bool operator>(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

  /// operator <=
  template <typename T>
  friend bool operator<=(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend bool operator<=(const T &value, const TensorSubscriptExp &tsubexp);

  friend bool operator<=(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator<=(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend bool operator<=(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

  /// operator >=
  template <typename T>
  friend bool operator>=(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend bool operator>=(const T &value, const TensorSubscriptExp &tsubexp);

  friend bool operator>=(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend bool operator>=(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend bool operator>=(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

  /// operator =
  template <typename T>
  void operator=(const T &value);

  /// operator <<
  friend std::ostream &operator<<(std::ostream &output, const TensorSubscriptExp &tsubexp);

  /// operator +
  template <typename T>
  friend TensorSubscriptExp &operator+(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend TensorSubscriptExp &operator+(const T &value, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator+(const TensorSubscriptExp &tsubexp, const float16 &value);

  friend TensorSubscriptExp &operator+(const float16 &value, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator+(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator+(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend TensorSubscriptExp &operator+(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

  /// operator -
  template <typename T>
  friend TensorSubscriptExp &operator-(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend TensorSubscriptExp &operator-(const T &value, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator-(const TensorSubscriptExp &tsubexp, const float16 &value);

  friend TensorSubscriptExp &operator-(const float16 &value, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator-(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator-(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend TensorSubscriptExp &operator-(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

  /// operator *
  template <typename T>
  friend TensorSubscriptExp &operator*(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend TensorSubscriptExp &operator*(const T &value, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator*(const TensorSubscriptExp &tsubexp, const float16 &value);

  friend TensorSubscriptExp &operator*(const float16 &value, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator*(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator*(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend TensorSubscriptExp &operator*(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

  /// operator /
  template <typename T>
  friend TensorSubscriptExp &operator/(const TensorSubscriptExp &tsubexp, const T &value);

  template <typename T>
  friend TensorSubscriptExp &operator/(const T &value, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator/(const TensorSubscriptExp &tsubexp, const float16 &value);

  friend TensorSubscriptExp &operator/(const float16 &value, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator/(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp);

  friend TensorSubscriptExp &operator/(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub);

  friend TensorSubscriptExp &operator/(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2);

 protected:
  std::string space;
  unsigned char *ptr_ = nullptr;
  DataType type_;
};

inline dsize_t TensorSubscript::calculate() const {
  if ((dsize_t)(index_.size()) != shape_->Size()) {
    MS_LOG(ERROR) << "The length of subscript " << index_.size() << " do not match tensor's dim " << shape_->Size();
    return 0;
  }
  dsize_t finPos = 0, base = 1, cur = 0, tar = 0;
  for (dsize_t i = index_.size() - 1; i >= 0; i--) {
    cur = index_[i];
    tar = (*shape_)[i];
    if (cur < -tar || cur >= tar) {
      MS_LOG(ERROR) << "index " << cur << " is out of bounds for dimension " << i << " with size " << tar;
      return 0;
    }
    if (cur < 0) cur += tar;
    finPos += cur * base;
    base *= tar;
  }
  return finPos;
}

/// operator implicit conversion
template <typename T>
inline TensorSubscript::operator T() const {
  if (isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return of type conversion is meaningless.";
    return 0;
  }
  T item = 0;
  dsize_t index = calculate();
  switch (GetType()) {
    case DataType::DE_INT32: {
      item = static_cast<T>(*(reinterpret_cast<int32_t *>(ptr_) + index));
      break;
    }
    case DataType::DE_UINT32: {
      item = static_cast<T>(*(reinterpret_cast<uint32_t *>(ptr_) + index));
      break;
    }
    case DataType::DE_FLOAT32: {
      item = static_cast<T>(*(reinterpret_cast<float *>(ptr_) + index));
      break;
    }
    case DataType::DE_BOOL: {
      item = static_cast<T>(*(reinterpret_cast<bool *>(ptr_) + index));
      break;
    }
    case DataType::DE_INT8: {
      item = static_cast<T>(*(reinterpret_cast<int8_t *>(ptr_) + index));
      break;
    }
    case DataType::DE_UINT8: {
      item = static_cast<T>(*(reinterpret_cast<uint8_t *>(ptr_) + index));
      break;
    }
    case DataType::DE_INT16: {
      item = static_cast<T>(*(reinterpret_cast<int16_t *>(ptr_) + index));
      break;
    }
    case DataType::DE_UINT16: {
      item = static_cast<T>(*(reinterpret_cast<uint16_t *>(ptr_) + index));
      break;
    }
    case DataType::DE_INT64: {
      item = static_cast<T>(*(reinterpret_cast<int64_t *>(ptr_) + index));
      break;
    }
    case DataType::DE_UINT64: {
      item = static_cast<T>(*(reinterpret_cast<uint64_t *>(ptr_) + index));
      break;
    }
    case DataType::DE_FLOAT16: {
      item = static_cast<T>(static_cast<float>(*(reinterpret_cast<float16 *>(ptr_) + index)));
      break;
    }
    case DataType::DE_FLOAT64: {
      item = static_cast<T>(*(reinterpret_cast<double *>(ptr_) + index));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return item;
}

/// operator ==
template <typename T>
inline bool operator==(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator==' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub) == value;
}

template <typename T>
inline bool operator==(const T &value, const TensorSubscript &tsub) {
  return tsub == value;
}

inline bool operator==(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty() || tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator==' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub1) == TensorSubscriptExp(tsub2);
}

/// operator !=
template <typename T>
inline bool operator!=(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator!=' is meaningless.";
    return false;
  }
  return !(TensorSubscriptExp(tsub) == value);
}

template <typename T>
inline bool operator!=(const T &value, const TensorSubscript &tsub) {
  return tsub != value;
}

inline bool operator!=(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty() || tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator!=' is meaningless.";
    return false;
  }
  return !(TensorSubscriptExp(tsub1) == TensorSubscriptExp(tsub2));
}

/// operator <
template <typename T>
inline bool operator<(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub) < value;
}

template <typename T>
inline bool operator<(const T &value, const TensorSubscript &tsub) {
  return tsub > value;
}

inline bool operator<(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty() || tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub1) < TensorSubscriptExp(tsub2);
}

/// operator >
template <typename T>
inline bool operator>(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub) > value;
}

template <typename T>
inline bool operator>(const T &value, const TensorSubscript &tsub) {
  return tsub < value;
}

inline bool operator>(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty() || tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub1) > TensorSubscriptExp(tsub2);
}

/// operator <=
template <typename T>
inline bool operator<=(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<=' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub) <= value;
}

template <typename T>
inline bool operator<=(const T &value, const TensorSubscript &tsub) {
  return tsub >= value;
}

inline bool operator<=(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty() || tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<=' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub1) <= TensorSubscriptExp(tsub2);
}

/// operator >=
template <typename T>
inline bool operator>=(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>=' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub) >= value;
}

template <typename T>
inline bool operator>=(const T &value, const TensorSubscript &tsub) {
  return tsub <= value;
}

inline bool operator>=(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty() || tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>=' is meaningless.";
    return false;
  }
  return TensorSubscriptExp(tsub1) >= TensorSubscriptExp(tsub2);
}

/// operator =
template <typename T>
inline void TensorSubscript::operator=(const T &value) {
  if (isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator=' is meaningless.";
    return;
  }
  dsize_t index = calculate();
  switch (GetType()) {
    case DataType::DE_INT32: {
      int32_t *item = reinterpret_cast<int32_t *>(ptr_) + index;
      *item = static_cast<int32_t>(value);
      break;
    }
    case DataType::DE_UINT32: {
      uint32_t *item = reinterpret_cast<uint32_t *>(ptr_) + index;
      *item = static_cast<uint32_t>(value);
      break;
    }
    case DataType::DE_FLOAT32: {
      float *item = reinterpret_cast<float *>(ptr_) + index;
      *item = static_cast<float>(value);
      break;
    }
    case DataType::DE_BOOL: {
      bool *item = reinterpret_cast<bool *>(ptr_) + index;
      *item = static_cast<bool>(value);
      break;
    }
    case DataType::DE_INT8: {
      int8_t *item = reinterpret_cast<int8_t *>(ptr_) + index;
      *item = static_cast<int8_t>(value);
      break;
    }
    case DataType::DE_UINT8: {
      uint8_t *item = reinterpret_cast<uint8_t *>(ptr_) + index;
      *item = static_cast<uint8_t>(value);
      break;
    }
    case DataType::DE_INT16: {
      int16_t *item = reinterpret_cast<int16_t *>(ptr_) + index;
      *item = static_cast<int16_t>(value);
      break;
    }
    case DataType::DE_UINT16: {
      uint16_t *item = reinterpret_cast<uint16_t *>(ptr_) + index;
      *item = static_cast<uint16_t>(value);
      break;
    }
    case DataType::DE_INT64: {
      int64_t *item = reinterpret_cast<int64_t *>(ptr_) + index;
      *item = static_cast<int64_t>(value);
      break;
    }
    case DataType::DE_UINT64: {
      uint64_t *item = reinterpret_cast<uint64_t *>(ptr_) + index;
      *item = static_cast<uint64_t>(value);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 *item = reinterpret_cast<float16 *>(ptr_) + index;
      *item = static_cast<float16>(value);
      break;
    }
    case DataType::DE_FLOAT64: {
      double *item = reinterpret_cast<double *>(ptr_) + index;
      *item = static_cast<double>(value);
      break;
    }
    case DataType::DE_BYTES: {
      unsigned char *item = reinterpret_cast<unsigned char *>(ptr_) + index;
      *item = static_cast<unsigned char>(value);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
}

inline void TensorSubscript::operator=(const TensorSubscript &tsub) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator=' is meaningless.";
    return;
  }
  switch (tsub.GetType()) {
    case DataType::DE_INT32: {
      *this = static_cast<int32_t>(tsub);
      break;
    }
    case DataType::DE_UINT32: {
      *this = static_cast<uint32_t>(tsub);
      break;
    }
    case DataType::DE_FLOAT32: {
      *this = static_cast<float>(tsub);
      break;
    }
    case DataType::DE_BOOL: {
      *this = static_cast<bool>(tsub);
      break;
    }
    case DataType::DE_INT8: {
      *this = static_cast<int8_t>(tsub);
      break;
    }
    case DataType::DE_UINT8: {
      *this = static_cast<uint8_t>(tsub);
      break;
    }
    case DataType::DE_INT16: {
      *this = static_cast<int16_t>(tsub);
      break;
    }
    case DataType::DE_UINT16: {
      *this = static_cast<uint16_t>(tsub);
      break;
    }
    case DataType::DE_INT64: {
      *this = static_cast<int64_t>(tsub);
      break;
    }
    case DataType::DE_UINT64: {
      *this = static_cast<uint64_t>(tsub);
      break;
    }
    case DataType::DE_FLOAT16: {
      *this = tsub.ToFloat16();
      break;
    }
    case DataType::DE_FLOAT64: {
      *this = static_cast<double>(tsub);
      break;
    }
    case DataType::DE_BYTES: {
      *this = static_cast<unsigned char>(tsub);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
}

inline void TensorSubscript::operator=(const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator=' is meaningless.";
    return;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      *this = static_cast<int32_t>(tsubexp);
      break;
    }
    case DataType::DE_UINT32: {
      *this = static_cast<uint32_t>(tsubexp);
      break;
    }
    case DataType::DE_FLOAT32: {
      *this = static_cast<float>(tsubexp);
      break;
    }
    case DataType::DE_BOOL: {
      *this = static_cast<bool>(tsubexp);
      break;
    }
    case DataType::DE_INT8: {
      *this = static_cast<int8_t>(tsubexp);
      break;
    }
    case DataType::DE_UINT8: {
      *this = static_cast<uint8_t>(tsubexp);
      break;
    }
    case DataType::DE_INT16: {
      *this = static_cast<int16_t>(tsubexp);
      break;
    }
    case DataType::DE_UINT16: {
      *this = static_cast<uint16_t>(tsubexp);
      break;
    }
    case DataType::DE_INT64: {
      *this = static_cast<int64_t>(tsubexp);
      break;
    }
    case DataType::DE_UINT64: {
      *this = static_cast<uint64_t>(tsubexp);
      break;
    }
    case DataType::DE_FLOAT16: {
      *this = tsubexp.ToFloat16();
      break;
    }
    case DataType::DE_FLOAT64: {
      *this = static_cast<double>(tsubexp);
      break;
    }
    case DataType::DE_BYTES: {
      *this = static_cast<unsigned char>(tsubexp);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
}

/// operator <<
inline std::ostream &operator<<(std::ostream &output, TensorSubscript &tsub) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<<' is meaningless.";
    return output;
  }
  switch (tsub.GetType()) {
    case DataType::DE_INT32: {
      output << static_cast<int32_t>(tsub);
      break;
    }
    case DataType::DE_UINT32: {
      output << static_cast<uint32_t>(tsub);
      break;
    }
    case DataType::DE_FLOAT32: {
      output << static_cast<float>(tsub);
      break;
    }
    case DataType::DE_BOOL: {
      output << static_cast<bool>(tsub);
      break;
    }
    case DataType::DE_INT8: {
      output << static_cast<int8_t>(tsub);
      break;
    }
    case DataType::DE_UINT8: {
      output << static_cast<uint8_t>(tsub);
      break;
    }
    case DataType::DE_INT16: {
      output << static_cast<int16_t>(tsub);
      break;
    }
    case DataType::DE_UINT16: {
      output << static_cast<uint16_t>(tsub);
      break;
    }
    case DataType::DE_INT64: {
      output << static_cast<int64_t>(tsub);
      break;
    }
    case DataType::DE_UINT64: {
      output << static_cast<uint64_t>(tsub);
      break;
    }
    case DataType::DE_FLOAT16: {
      output << tsub.ToFloat16();
      break;
    }
    case DataType::DE_FLOAT64: {
      output << static_cast<double>(tsub);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return output;
}

/// operator +
template <typename T>
inline TensorSubscriptExp operator+(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator+' is meaningless.";
    return TensorSubscriptExp(tsub);
  }
  return TensorSubscriptExp(tsub) + value;
}

template <typename T>
inline TensorSubscriptExp operator+(const T &value, const TensorSubscript &tsub) {
  return tsub + value;
}

inline TensorSubscriptExp operator+(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator+' is meaningless.";
    return TensorSubscriptExp(tsub1);
  }
  if (tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator+' is meaningless.";
    return TensorSubscriptExp(tsub2);
  }
  return TensorSubscriptExp(tsub1) + TensorSubscriptExp(tsub2);
}

/// operator -
template <typename T>
inline TensorSubscriptExp operator-(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return TensorSubscriptExp(tsub);
  }
  return TensorSubscriptExp(tsub) - value;
}

template <typename T>
inline TensorSubscriptExp operator-(const T &value, const TensorSubscript &tsub) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return TensorSubscriptExp(tsub);
  }
  return value - TensorSubscriptExp(tsub);
}

inline TensorSubscriptExp operator-(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return TensorSubscriptExp(tsub1);
  }
  if (tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return TensorSubscriptExp(tsub2);
  }
  return TensorSubscriptExp(tsub1) - TensorSubscriptExp(tsub2);
}

/// operator *
template <typename T>
inline TensorSubscriptExp operator*(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator*' is meaningless.";
    return TensorSubscriptExp(tsub);
  }
  return TensorSubscriptExp(tsub) * value;
}

template <typename T>
inline TensorSubscriptExp operator*(const T &value, const TensorSubscript &tsub) {
  return tsub * value;
}

inline TensorSubscriptExp operator*(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator*' is meaningless.";
    return TensorSubscriptExp(tsub1);
  }
  if (tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator*' is meaningless.";
    return TensorSubscriptExp(tsub2);
  }
  return TensorSubscriptExp(tsub1) * TensorSubscriptExp(tsub2);
}

/// operator /
template <typename T>
inline TensorSubscriptExp operator/(const TensorSubscript &tsub, const T &value) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return TensorSubscriptExp(tsub);
  }
  if (value == 0) {
    MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
    return TensorSubscriptExp(tsub);
  }
  return TensorSubscriptExp(tsub) / value;
}

template <typename T>
inline TensorSubscriptExp operator/(const T &value, const TensorSubscript &tsub) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return TensorSubscriptExp(tsub);
  }
  TensorSubscriptExp tsubexp = TensorSubscriptExp(tsub);
  if (tsubexp == 0) {
    MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
    return TensorSubscriptExp(tsubexp);
  }
  return value / tsubexp;
}

inline TensorSubscriptExp operator/(const TensorSubscript &tsub1, const TensorSubscript &tsub2) {
  if (tsub1.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return TensorSubscriptExp(tsub1);
  }
  if (tsub2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return TensorSubscriptExp(tsub2);
  }
  TensorSubscriptExp tsubexp2 = TensorSubscriptExp(tsub2);
  if (tsubexp2 == 0) {
    MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
    return TensorSubscriptExp(tsubexp2);
  }
  return TensorSubscriptExp(tsub1) / tsubexp2;
}

/////////////////////
inline TensorSubscriptExp::TensorSubscriptExp(const TensorSubscript &tsub) {
  if (tsub.isEmpty()) return;
  uint8_t bsize = tsub.type_.SizeInBytes();
  space.resize(bsize);
  ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
  dsize_t index = tsub.calculate();
  unsigned char *item = tsub.ptr_ + index * bsize;
  for (int8_t i = 0; i < bsize; i++) ptr_[i] = item[i];
  type_ = DataType(tsub.GetType());
}

inline TensorSubscriptExp::TensorSubscriptExp(const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty()) return;
  uint8_t bsize = tsubexp.type_.SizeInBytes();
  space.resize(bsize);
  ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
  for (int8_t i = 0; i < bsize; i++) ptr_[i] = tsubexp.ptr_[i];
  type_ = DataType(tsubexp.GetType());
}

template <typename T>
inline TensorSubscriptExp::operator T() const {
  if (isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return of type conversion is meaningless.";
    return 0;
  }
  T item = 0;
  switch (GetType()) {
    case DataType::DE_INT32: {
      item = static_cast<T>(*reinterpret_cast<int32_t *>(ptr_));
      break;
    }
    case DataType::DE_UINT32: {
      item = static_cast<T>(*reinterpret_cast<uint32_t *>(ptr_));
      break;
    }
    case DataType::DE_FLOAT32: {
      item = static_cast<T>(*reinterpret_cast<float *>(ptr_));
      break;
    }
    case DataType::DE_BOOL: {
      item = static_cast<T>(*reinterpret_cast<bool *>(ptr_));
      break;
    }
    case DataType::DE_INT8: {
      item = static_cast<T>(*reinterpret_cast<int8_t *>(ptr_));
      break;
    }
    case DataType::DE_UINT8: {
      item = static_cast<T>(*reinterpret_cast<uint8_t *>(ptr_));
      break;
    }
    case DataType::DE_INT16: {
      item = static_cast<T>(*reinterpret_cast<int16_t *>(ptr_));
      break;
    }
    case DataType::DE_UINT16: {
      item = static_cast<T>(*reinterpret_cast<uint16_t *>(ptr_));
      break;
    }
    case DataType::DE_INT64: {
      item = static_cast<T>(*reinterpret_cast<int64_t *>(ptr_));
      break;
    }
    case DataType::DE_UINT64: {
      item = static_cast<T>(*reinterpret_cast<uint64_t *>(ptr_));
      break;
    }
    case DataType::DE_FLOAT16: {
      item = static_cast<T>(*reinterpret_cast<float16 *>(ptr_));
      break;
    }
    case DataType::DE_FLOAT64: {
      item = static_cast<T>(*reinterpret_cast<double *>(ptr_));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return item;
}

template <typename T>
inline bool isNum(const T &value) {
  if (typeid(T) == typeid(uint8_t) || typeid(T) == typeid(int8_t) || typeid(T) == typeid(uint16_t) ||
      typeid(T) == typeid(int16_t) || typeid(T) == typeid(uint32_t) || typeid(T) == typeid(int32_t) ||
      typeid(T) == typeid(uint64_t) || typeid(T) == typeid(int64_t) || typeid(T) == typeid(float16) ||
      typeid(T) == typeid(float32) || typeid(T) == typeid(float64))
    return true;
  return false;
}

template <typename T, typename U>
inline bool comEqual(const T &v1, const U &v2) {
  if (!isNum(v1) && !isNum(v2)) return static_cast<unsigned char>(v1) == static_cast<unsigned char>(v2);
  if (!isNum(v1) || !isNum(v2)) return false;
  return static_cast<double>(v1) == static_cast<double>(v2);
}

template <typename T, typename U>
inline bool comLess(const T &v1, const U &v2) {
  if (!isNum(v1) || !isNum(v2)) return false;
  return static_cast<double>(v1) < static_cast<double>(v2);
}

template <typename T, typename U>
inline bool comGreater(const T &v1, const U &v2) {
  if (!isNum(v1) || !isNum(v2)) return false;
  return static_cast<double>(v1) > static_cast<double>(v2);
}

/// operator ==
template <typename T>
inline bool operator==(const TensorSubscriptExp &tsubexp, const T &value) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator==' is meaningless.";
    return false;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      return comEqual(static_cast<int32_t>(tsubexp), value);
    }
    case DataType::DE_UINT32: {
      return comEqual(static_cast<uint32_t>(tsubexp), value);
    }
    case DataType::DE_FLOAT32: {
      return comEqual(static_cast<float>(tsubexp), value);
    }
    case DataType::DE_BOOL: {
      return comEqual(static_cast<bool>(tsubexp), value);
    }
    case DataType::DE_INT8: {
      return comEqual(static_cast<int8_t>(tsubexp), value);
    }
    case DataType::DE_UINT8: {
      return comEqual(static_cast<uint8_t>(tsubexp), value);
    }
    case DataType::DE_INT16: {
      return comEqual(static_cast<int16_t>(tsubexp), value);
    }
    case DataType::DE_UINT16: {
      return comEqual(static_cast<uint16_t>(tsubexp), value);
    }
    case DataType::DE_INT64: {
      return comEqual(static_cast<int64_t>(tsubexp), value);
    }
    case DataType::DE_UINT64: {
      return comEqual(static_cast<int64_t>(tsubexp), value);
    }
    case DataType::DE_FLOAT16: {
      return comEqual(tsubexp.ToFloat16(), value);
    }
    case DataType::DE_FLOAT64: {
      return comEqual(static_cast<double>(tsubexp), value);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return false;
    }
  }
}

template <typename T>
inline bool operator==(const T &value, const TensorSubscriptExp &tsubexp) {
  return tsubexp == value;
}

inline bool operator==(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  return tsubexp == TensorSubscriptExp(tsub);
}

inline bool operator==(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) { return tsubexp == tsub; }

inline bool operator==(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty() || tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator==' is meaningless.";
    return false;
  }
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 == static_cast<int32_t>(tsubexp2);
    }
    case DataType::DE_UINT32: {
      return tsubexp1 == static_cast<uint32_t>(tsubexp2);
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 == static_cast<float>(tsubexp2);
    }
    case DataType::DE_BOOL: {
      return tsubexp1 == static_cast<bool>(tsubexp2);
    }
    case DataType::DE_INT8: {
      return tsubexp1 == static_cast<int8_t>(tsubexp2);
    }
    case DataType::DE_UINT8: {
      return tsubexp1 == static_cast<uint8_t>(tsubexp2);
    }
    case DataType::DE_INT16: {
      return tsubexp1 == static_cast<int16_t>(tsubexp2);
    }
    case DataType::DE_UINT16: {
      return tsubexp1 == static_cast<uint16_t>(tsubexp2);
    }
    case DataType::DE_INT64: {
      return tsubexp1 == static_cast<int64_t>(tsubexp2);
    }
    case DataType::DE_UINT64: {
      return tsubexp1 == static_cast<uint64_t>(tsubexp2);
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 == tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 == static_cast<double>(tsubexp2);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return false;
    }
  }
}

/// operator !=
template <typename T>
inline bool operator!=(const TensorSubscriptExp &tsubexp, const T &value) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator!=' is meaningless.";
    return false;
  }
  return !(tsubexp == value);
}

template <typename T>
inline bool operator!=(const T &value, const TensorSubscriptExp &tsubexp) {
  return tsubexp != value;
}

inline bool operator!=(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  if (tsubexp.isEmpty() || tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator!=' is meaningless.";
    return false;
  }
  return !(tsubexp == TensorSubscriptExp(tsub));
}

inline bool operator!=(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) { return tsubexp != tsub; }

inline bool operator!=(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty() || tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator!=' is meaningless.";
    return false;
  }
  return !(tsubexp1 == tsubexp2);
}

/// operator <
template <typename T>
inline bool operator<(const TensorSubscriptExp &tsubexp, const T &value) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<' is meaningless.";
    return false;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      return comLess(static_cast<int32_t>(tsubexp), value);
    }
    case DataType::DE_UINT32: {
      return comLess(static_cast<uint32_t>(tsubexp), value);
    }
    case DataType::DE_FLOAT32: {
      return comLess(static_cast<float>(tsubexp), value);
    }
    case DataType::DE_BOOL: {
      return comLess(static_cast<bool>(tsubexp), value);
    }
    case DataType::DE_INT8: {
      return comLess(static_cast<int8_t>(tsubexp), value);
    }
    case DataType::DE_UINT8: {
      return comLess(static_cast<uint8_t>(tsubexp), value);
    }
    case DataType::DE_INT16: {
      return comLess(static_cast<int16_t>(tsubexp), value);
    }
    case DataType::DE_UINT16: {
      return comLess(static_cast<uint16_t>(tsubexp), value);
    }
    case DataType::DE_INT64: {
      return comLess(static_cast<int64_t>(tsubexp), value);
    }
    case DataType::DE_UINT64: {
      return comLess(static_cast<int64_t>(tsubexp), value);
    }
    case DataType::DE_FLOAT16: {
      return comLess(tsubexp.ToFloat16(), value);
    }
    case DataType::DE_FLOAT64: {
      return comLess(static_cast<double>(tsubexp), value);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return false;
    }
  }
}

template <typename T>
inline bool operator<(const T &value, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<' is meaningless.";
    return false;
  }
  return tsubexp > value;
}

inline bool operator<(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  if (tsubexp.isEmpty() || tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<' is meaningless.";
    return false;
  }
  return tsubexp < TensorSubscriptExp(tsub);
}

inline bool operator<(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty() || tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<' is meaningless.";
    return false;
  }
  return tsubexp > tsub;
}

inline bool operator<(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty() || tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<' is meaningless.";
    return false;
  }
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 < static_cast<int32_t>(tsubexp2);
    }
    case DataType::DE_UINT32: {
      return tsubexp1 < static_cast<uint32_t>(tsubexp2);
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 < static_cast<float>(tsubexp2);
    }
    case DataType::DE_BOOL: {
      return tsubexp1 < static_cast<bool>(tsubexp2);
    }
    case DataType::DE_INT8: {
      return tsubexp1 < static_cast<int8_t>(tsubexp2);
    }
    case DataType::DE_UINT8: {
      return tsubexp1 < static_cast<uint8_t>(tsubexp2);
    }
    case DataType::DE_INT16: {
      return tsubexp1 < static_cast<int16_t>(tsubexp2);
    }
    case DataType::DE_UINT16: {
      return tsubexp1 < static_cast<uint16_t>(tsubexp2);
    }
    case DataType::DE_INT64: {
      return tsubexp1 < static_cast<int64_t>(tsubexp2);
    }
    case DataType::DE_UINT64: {
      return tsubexp1 < static_cast<uint64_t>(tsubexp2);
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 < tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 < static_cast<double>(tsubexp2);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return false;
    }
  }
}

/// operator >
template <typename T>
inline bool operator>(const TensorSubscriptExp &tsubexp, const T &value) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>' is meaningless.";
    return false;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      return comGreater(static_cast<int32_t>(tsubexp), value);
    }
    case DataType::DE_UINT32: {
      return comGreater(static_cast<uint32_t>(tsubexp), value);
    }
    case DataType::DE_FLOAT32: {
      return comGreater(static_cast<float>(tsubexp), value);
    }
    case DataType::DE_BOOL: {
      return comGreater(static_cast<bool>(tsubexp), value);
    }
    case DataType::DE_INT8: {
      return comGreater(static_cast<int8_t>(tsubexp), value);
    }
    case DataType::DE_UINT8: {
      return comGreater(static_cast<uint8_t>(tsubexp), value);
    }
    case DataType::DE_INT16: {
      return comGreater(static_cast<int16_t>(tsubexp), value);
    }
    case DataType::DE_UINT16: {
      return comGreater(static_cast<uint16_t>(tsubexp), value);
    }
    case DataType::DE_INT64: {
      return comGreater(static_cast<int64_t>(tsubexp), value);
    }
    case DataType::DE_UINT64: {
      return comGreater(static_cast<int64_t>(tsubexp), value);
    }
    case DataType::DE_FLOAT16: {
      return comGreater(tsubexp.ToFloat16(), value);
    }
    case DataType::DE_FLOAT64: {
      return comGreater(static_cast<double>(tsubexp), value);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return false;
    }
  }
}

template <typename T>
inline bool operator>(const T &value, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>' is meaningless.";
    return false;
  }
  return tsubexp < value;
}

inline bool operator>(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  if (tsubexp.isEmpty() || tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>' is meaningless.";
    return false;
  }
  return tsubexp > TensorSubscriptExp(tsub);
}

inline bool operator>(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty() || tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>' is meaningless.";
    return false;
  }
  return tsubexp < tsub;
}

inline bool operator>(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty() || tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>' is meaningless.";
    return false;
  }
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 > static_cast<int32_t>(tsubexp2);
    }
    case DataType::DE_UINT32: {
      return tsubexp1 > static_cast<uint32_t>(tsubexp2);
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 > static_cast<float>(tsubexp2);
    }
    case DataType::DE_BOOL: {
      return tsubexp1 > static_cast<bool>(tsubexp2);
    }
    case DataType::DE_INT8: {
      return tsubexp1 > static_cast<int8_t>(tsubexp2);
    }
    case DataType::DE_UINT8: {
      return tsubexp1 > static_cast<uint8_t>(tsubexp2);
    }
    case DataType::DE_INT16: {
      return tsubexp1 > static_cast<int16_t>(tsubexp2);
    }
    case DataType::DE_UINT16: {
      return tsubexp1 > static_cast<uint16_t>(tsubexp2);
    }
    case DataType::DE_INT64: {
      return tsubexp1 > static_cast<int64_t>(tsubexp2);
    }
    case DataType::DE_UINT64: {
      return tsubexp1 > static_cast<uint64_t>(tsubexp2);
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 > tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 > static_cast<double>(tsubexp2);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return false;
    }
  }
}

/// operator <=
template <typename T>
inline bool operator<=(const TensorSubscriptExp &tsubexp, const T &value) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<=' is meaningless.";
    return false;
  }
  return (tsubexp < value) || (tsubexp == value);
}

template <typename T>
inline bool operator<=(const T &value, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<=' is meaningless.";
    return false;
  }
  return tsubexp >= value;
}

inline bool operator<=(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  if (tsubexp.isEmpty() || tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<=' is meaningless.";
    return false;
  }
  return tsubexp <= TensorSubscriptExp(tsub);
}

inline bool operator<=(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty() || tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<=' is meaningless.";
    return false;
  }
  return tsubexp >= tsub;
}

inline bool operator<=(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty() || tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<=' is meaningless.";
    return false;
  }
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 <= static_cast<int32_t>(tsubexp2);
    }
    case DataType::DE_UINT32: {
      return tsubexp1 <= static_cast<uint32_t>(tsubexp2);
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 <= static_cast<float>(tsubexp2);
    }
    case DataType::DE_BOOL: {
      return tsubexp1 <= static_cast<bool>(tsubexp2);
    }
    case DataType::DE_INT8: {
      return tsubexp1 <= static_cast<int8_t>(tsubexp2);
    }
    case DataType::DE_UINT8: {
      return tsubexp1 <= static_cast<uint8_t>(tsubexp2);
    }
    case DataType::DE_INT16: {
      return tsubexp1 <= static_cast<int16_t>(tsubexp2);
    }
    case DataType::DE_UINT16: {
      return tsubexp1 <= static_cast<uint16_t>(tsubexp2);
    }
    case DataType::DE_INT64: {
      return tsubexp1 <= static_cast<int64_t>(tsubexp2);
    }
    case DataType::DE_UINT64: {
      return tsubexp1 <= static_cast<uint64_t>(tsubexp2);
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 <= tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 <= static_cast<double>(tsubexp2);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return false;
    }
  }
}

/// operator >=
template <typename T>
inline bool operator>=(const TensorSubscriptExp &tsubexp, const T &value) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>=' is meaningless.";
    return false;
  }
  return (tsubexp > value) || (tsubexp == value);
}

template <typename T>
inline bool operator>=(const T &value, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>=' is meaningless.";
    return false;
  }
  return tsubexp <= value;
}

inline bool operator>=(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  if (tsubexp.isEmpty() || tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>=' is meaningless.";
    return false;
  }
  return tsubexp >= TensorSubscriptExp(tsub);
}

inline bool operator>=(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty() || tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>=' is meaningless.";
    return false;
  }
  return tsubexp <= tsub;
}

inline bool operator>=(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty() || tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator>=' is meaningless.";
    return false;
  }
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 >= static_cast<int32_t>(tsubexp2);
    }
    case DataType::DE_UINT32: {
      return tsubexp1 >= static_cast<uint32_t>(tsubexp2);
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 >= static_cast<float>(tsubexp2);
    }
    case DataType::DE_BOOL: {
      return tsubexp1 >= static_cast<bool>(tsubexp2);
    }
    case DataType::DE_INT8: {
      return tsubexp1 >= static_cast<int8_t>(tsubexp2);
    }
    case DataType::DE_UINT8: {
      return tsubexp1 >= static_cast<uint8_t>(tsubexp2);
    }
    case DataType::DE_INT16: {
      return tsubexp1 >= static_cast<int16_t>(tsubexp2);
    }
    case DataType::DE_UINT16: {
      return tsubexp1 >= static_cast<uint16_t>(tsubexp2);
    }
    case DataType::DE_INT64: {
      return tsubexp1 >= static_cast<int64_t>(tsubexp2);
    }
    case DataType::DE_UINT64: {
      return tsubexp1 >= static_cast<uint64_t>(tsubexp2);
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 >= tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 >= static_cast<double>(tsubexp2);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return false;
    }
  }
}

/// operator =
template <typename T>
inline void TensorSubscriptExp::operator=(const T &value) {
  if (ptr_ != nullptr) {
    space.clear();
    ptr_ = nullptr;
  }
  if (typeid(T) == typeid(bool)) {
    type_ = DataType(DataType::DE_BOOL);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<bool *>(ptr_)) = static_cast<bool>(value);
  } else if (typeid(T) == typeid(int8_t)) {
    type_ = DataType(DataType::DE_INT8);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<int8_t *>(ptr_)) = static_cast<int8_t>(value);
  } else if (typeid(T) == typeid(uint8_t)) {
    type_ = DataType(DataType::DE_UINT8);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<uint8_t *>(ptr_)) = static_cast<uint8_t>(value);
  } else if (typeid(T) == typeid(int16_t)) {
    type_ = DataType(DataType::DE_INT16);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<int16_t *>(ptr_)) = static_cast<int16_t>(value);
  } else if (typeid(T) == typeid(uint16_t)) {
    type_ = DataType(DataType::DE_UINT16);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<uint16_t *>(ptr_)) = static_cast<uint16_t>(value);
  } else if (typeid(T) == typeid(int32_t)) {
    type_ = DataType(DataType::DE_INT32);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<int32_t *>(ptr_)) = static_cast<int32_t>(value);
  } else if (typeid(T) == typeid(uint32_t)) {
    type_ = DataType(DataType::DE_UINT32);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<uint32_t *>(ptr_)) = static_cast<uint32_t>(value);
  } else if (typeid(T) == typeid(int64_t)) {
    type_ = DataType(DataType::DE_INT64);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<int64_t *>(ptr_)) = static_cast<int64_t>(value);
  } else if (typeid(T) == typeid(uint64_t)) {
    type_ = DataType(DataType::DE_UINT64);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<uint64_t *>(ptr_)) = static_cast<uint64_t>(value);
  } else if (typeid(T) == typeid(float16)) {
    type_ = DataType(DataType::DE_FLOAT16);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<float16 *>(ptr_)) = static_cast<float16>(value);
  } else if (typeid(T) == typeid(float32)) {
    type_ = DataType(DataType::DE_FLOAT32);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<float *>(ptr_)) = static_cast<float>(value);
  } else if (typeid(T) == typeid(float64)) {
    type_ = DataType(DataType::DE_FLOAT64);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<double *>(ptr_)) = static_cast<double>(value);
  } else if (typeid(T) == typeid(unsigned char)) {
    type_ = DataType(DataType::DE_BYTES);
    space.resize(type_.SizeInBytes());
    ptr_ = reinterpret_cast<unsigned char *>(const_cast<char *>(space.c_str()));
    *(reinterpret_cast<unsigned char *>(ptr_)) = static_cast<unsigned char>(value);
  } else {
    type_ = DataType(DataType::DE_UNKNOWN);
  }
}

/// operator <<
inline std::ostream &operator<<(std::ostream &output, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<<' is meaningless.";
    return output;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      output << static_cast<int32_t>(tsubexp);
      break;
    }
    case DataType::DE_UINT32: {
      output << static_cast<uint32_t>(tsubexp);
      break;
    }
    case DataType::DE_FLOAT32: {
      output << static_cast<float>(tsubexp);
      break;
    }
    case DataType::DE_BOOL: {
      output << static_cast<bool>(tsubexp);
      break;
    }
    case DataType::DE_INT8: {
      output << static_cast<int8_t>(tsubexp);
      break;
    }
    case DataType::DE_UINT8: {
      output << static_cast<uint8_t>(tsubexp);
      break;
    }
    case DataType::DE_INT16: {
      output << static_cast<int16_t>(tsubexp);
      break;
    }
    case DataType::DE_UINT16: {
      output << static_cast<uint16_t>(tsubexp);
      break;
    }
    case DataType::DE_INT64: {
      output << static_cast<int64_t>(tsubexp);
      break;
    }
    case DataType::DE_UINT64: {
      output << static_cast<uint64_t>(tsubexp);
      break;
    }
    case DataType::DE_FLOAT16: {
      output << tsubexp.ToFloat16();
      break;
    }
    case DataType::DE_FLOAT64: {
      output << static_cast<double>(tsubexp);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return output;
}

/// operator +
template <typename T>
inline TensorSubscriptExp &operator+(const TensorSubscriptExp &tsubexp, const T &value) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator+' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (static_cast<int32_t>(tsubexp) + value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (static_cast<uint32_t>(tsubexp) + value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(tsubexp) + value);
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (static_cast<bool>(tsubexp) + value);
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (static_cast<int8_t>(tsubexp) + value);
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (static_cast<uint8_t>(tsubexp) + value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (static_cast<int16_t>(tsubexp) + value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (static_cast<uint16_t>(tsubexp) + value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (static_cast<int64_t>(tsubexp) + value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (static_cast<uint64_t>(tsubexp) + value);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float32))
        tsubexp_ = (static_cast<float>(item) + value);
      else if (typeid(T) == typeid(float64))
        tsubexp_ = (static_cast<double>(item) + value);
      else
        tsubexp_ = (item + static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(tsubexp) + value);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

template <typename T>
inline TensorSubscriptExp &operator+(const T &value, const TensorSubscriptExp &tsubexp) {
  return tsubexp + value;
}

inline TensorSubscriptExp &operator+(const TensorSubscriptExp &tsubexp, const float16 &value) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator+' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(tsubexp) + static_cast<float>(value));
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_FLOAT16: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(tsubexp) + static_cast<double>(value));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

inline TensorSubscriptExp &operator+(const float16 &value, const TensorSubscriptExp &tsubexp) {
  return tsubexp + value;
}

inline TensorSubscriptExp &operator+(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) {
  return tsubexp + tsub;
}

inline TensorSubscriptExp &operator+(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  return tsubexp + TensorSubscriptExp(tsub);
}

inline TensorSubscriptExp &operator+(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator+' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp1);
  }
  if (tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator+' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp2);
  }
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 + static_cast<int32_t>(tsubexp2);
    }
    case DataType::DE_UINT32: {
      return tsubexp1 + static_cast<uint32_t>(tsubexp2);
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 + static_cast<float>(tsubexp2);
    }
    case DataType::DE_BOOL: {
      return tsubexp1 + static_cast<bool>(tsubexp2);
    }
    case DataType::DE_INT8: {
      return tsubexp1 + static_cast<int8_t>(tsubexp2);
    }
    case DataType::DE_UINT8: {
      return tsubexp1 + static_cast<uint8_t>(tsubexp2);
    }
    case DataType::DE_INT16: {
      return tsubexp1 + static_cast<int16_t>(tsubexp2);
    }
    case DataType::DE_UINT16: {
      return tsubexp1 + static_cast<uint16_t>(tsubexp2);
    }
    case DataType::DE_INT64: {
      return tsubexp1 + static_cast<int64_t>(tsubexp2);
    }
    case DataType::DE_UINT64: {
      return tsubexp1 + static_cast<uint64_t>(tsubexp2);
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 + tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 + static_cast<double>(tsubexp2);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return const_cast<TensorSubscriptExp &>(tsubexp1);
    }
  }
}

/// operator -
template <typename T>
inline TensorSubscriptExp &operator-(const TensorSubscriptExp &tsubexp, const T &value) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (static_cast<int32_t>(tsubexp) - value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (static_cast<uint32_t>(tsubexp) - value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(tsubexp) - value);
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (static_cast<bool>(tsubexp) - value);
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (static_cast<int8_t>(tsubexp) - value);
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (static_cast<uint8_t>(tsubexp) - value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (static_cast<int16_t>(tsubexp) - value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (static_cast<uint16_t>(tsubexp) - value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (static_cast<int64_t>(tsubexp) - value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (static_cast<uint64_t>(tsubexp) - value);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float32))
        tsubexp_ = (static_cast<float>(item) - value);
      else if (typeid(T) == typeid(float64))
        tsubexp_ = (static_cast<double>(item) - value);
      else
        tsubexp_ = (item - static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(tsubexp) - value);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

template <typename T>
inline TensorSubscriptExp &operator-(const T &value, const TensorSubscriptExp &tsubexp) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (value - static_cast<int32_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (value - static_cast<uint32_t>(tsubexp));
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (value - static_cast<float>(tsubexp));
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (value - static_cast<bool>(tsubexp));
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (value - static_cast<int8_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (value - static_cast<uint8_t>(tsubexp));
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (value - static_cast<int16_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (value - static_cast<uint16_t>(tsubexp));
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (value - static_cast<int64_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (value - static_cast<uint64_t>(tsubexp));
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float32))
        tsubexp_ = (value - static_cast<float>(item));
      else if (typeid(T) == typeid(float64))
        tsubexp_ = (value - static_cast<double>(item));
      else
        tsubexp_ = (static_cast<float16>(value) - item);
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (value - static_cast<double>(tsubexp));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

inline TensorSubscriptExp &operator-(const TensorSubscriptExp &tsubexp, const float16 &value) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(tsubexp) - static_cast<float>(value));
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_FLOAT16: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(tsubexp) - static_cast<double>(value));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

inline TensorSubscriptExp &operator-(const float16 &value, const TensorSubscriptExp &tsubexp) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(value) - static_cast<float>(tsubexp));
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_FLOAT16: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(value) - static_cast<double>(tsubexp));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

inline TensorSubscriptExp &operator-(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) {
  return TensorSubscriptExp(tsub) - tsubexp;
}

inline TensorSubscriptExp &operator-(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  return tsubexp - TensorSubscriptExp(tsub);
}

inline TensorSubscriptExp &operator-(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp1);
  }
  if (tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp2);
  }
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 - static_cast<int32_t>(tsubexp2);
    }
    case DataType::DE_UINT32: {
      return tsubexp1 - static_cast<uint32_t>(tsubexp2);
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 - static_cast<float>(tsubexp2);
    }
    case DataType::DE_BOOL: {
      return tsubexp1 - static_cast<bool>(tsubexp2);
    }
    case DataType::DE_INT8: {
      return tsubexp1 - static_cast<int8_t>(tsubexp2);
    }
    case DataType::DE_UINT8: {
      return tsubexp1 - static_cast<uint8_t>(tsubexp2);
    }
    case DataType::DE_INT16: {
      return tsubexp1 - static_cast<int16_t>(tsubexp2);
    }
    case DataType::DE_UINT16: {
      return tsubexp1 - static_cast<uint16_t>(tsubexp2);
    }
    case DataType::DE_INT64: {
      return tsubexp1 - static_cast<int64_t>(tsubexp2);
    }
    case DataType::DE_UINT64: {
      return tsubexp1 - static_cast<uint64_t>(tsubexp2);
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 - tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 - static_cast<double>(tsubexp2);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return const_cast<TensorSubscriptExp &>(tsubexp1);
    }
  }
}

/// operator *
template <typename T>
inline TensorSubscriptExp &operator*(const TensorSubscriptExp &tsubexp, const T &value) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator*' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (static_cast<int32_t>(tsubexp) * value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (static_cast<uint32_t>(tsubexp) * value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(tsubexp) * value);

      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (static_cast<bool>(tsubexp) * value);

      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (static_cast<int8_t>(tsubexp) * value);

      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (static_cast<uint8_t>(tsubexp) * value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (static_cast<int16_t>(tsubexp) * value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (static_cast<uint16_t>(tsubexp) * value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (static_cast<int64_t>(tsubexp) * value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (static_cast<uint64_t>(tsubexp) * value);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float32))
        tsubexp_ = (static_cast<float>(item) * value);
      else if (typeid(T) == typeid(float64))
        tsubexp_ = (static_cast<double>(item) * value);
      else
        tsubexp_ = (item * static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(tsubexp) * value);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

template <typename T>
inline TensorSubscriptExp &operator*(const T &value, const TensorSubscriptExp &tsubexp) {
  return tsubexp * value;
}

inline TensorSubscriptExp &operator*(const TensorSubscriptExp &tsubexp, const float16 &value) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator*' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(tsubexp) * static_cast<float>(value));
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_FLOAT16: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(tsubexp) * static_cast<double>(value));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

inline TensorSubscriptExp &operator*(const float16 &value, const TensorSubscriptExp &tsubexp) {
  return tsubexp * value;
}

inline TensorSubscriptExp &operator*(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) {
  return TensorSubscriptExp(tsub) * tsubexp;
}

inline TensorSubscriptExp &operator*(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  return tsub * tsubexp;
}

inline TensorSubscriptExp &operator*(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator*' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp1);
  }
  if (tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator*' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp2);
  }
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 * static_cast<int32_t>(tsubexp2);
    }
    case DataType::DE_UINT32: {
      return tsubexp1 * static_cast<uint32_t>(tsubexp2);
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 * static_cast<float>(tsubexp2);
    }
    case DataType::DE_BOOL: {
      return tsubexp1 * static_cast<bool>(tsubexp2);
    }
    case DataType::DE_INT8: {
      return tsubexp1 * static_cast<int8_t>(tsubexp2);
    }
    case DataType::DE_UINT8: {
      return tsubexp1 * static_cast<uint8_t>(tsubexp2);
    }
    case DataType::DE_INT16: {
      return tsubexp1 * static_cast<int16_t>(tsubexp2);
    }
    case DataType::DE_UINT16: {
      return tsubexp1 * static_cast<uint16_t>(tsubexp2);
    }
    case DataType::DE_INT64: {
      return tsubexp1 * static_cast<int64_t>(tsubexp2);
    }
    case DataType::DE_UINT64: {
      return tsubexp1 * static_cast<uint64_t>(tsubexp2);
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 * tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 * static_cast<double>(tsubexp2);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return const_cast<TensorSubscriptExp &>(tsubexp1);
    }
  }
}

/// operator /
template <typename T>
inline TensorSubscriptExp &operator/(const TensorSubscriptExp &tsubexp, const T &value) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  if (value == 0) {
    MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (static_cast<int32_t>(tsubexp) / value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (static_cast<uint32_t>(tsubexp) / value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(tsubexp) / value);

      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (static_cast<bool>(tsubexp) / value);

      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (static_cast<int8_t>(tsubexp) / value);

      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (static_cast<uint8_t>(tsubexp) / value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (static_cast<int16_t>(tsubexp) / value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (static_cast<uint16_t>(tsubexp) / value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (static_cast<int64_t>(tsubexp) / value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (static_cast<uint64_t>(tsubexp) / value);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float32))
        tsubexp_ = (static_cast<float>(item) / value);
      else if (typeid(T) == typeid(float64))
        tsubexp_ = (static_cast<double>(item) / value);
      else
        tsubexp_ = (item / static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(tsubexp) / value);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

template <typename T>
inline TensorSubscriptExp &operator/(const T &value, const TensorSubscriptExp &tsubexp) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  if (tsubexp == 0) {
    MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (value / static_cast<int32_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (value / static_cast<uint32_t>(tsubexp));
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (value / static_cast<float>(tsubexp));
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (value / static_cast<bool>(tsubexp));
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (value / static_cast<int8_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (value / static_cast<uint8_t>(tsubexp));
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (value / static_cast<int16_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (value / static_cast<uint16_t>(tsubexp));
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (value / static_cast<int64_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (value / static_cast<uint64_t>(tsubexp));
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (item == float16(0)) {
        MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
        return tsubexp_;
      }
      if (typeid(T) == typeid(float32))
        tsubexp_ = (value / static_cast<float>(item));
      else if (typeid(T) == typeid(float64))
        tsubexp_ = (value / static_cast<double>(item));
      else
        tsubexp_ = (static_cast<float16>(value) / static_cast<float16>(item));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (value / static_cast<double>(tsubexp));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

inline TensorSubscriptExp &operator/(const TensorSubscriptExp &tsubexp, const float16 &value) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  if (value == float16(0)) {
    MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(tsubexp) / static_cast<float>(value));
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT16: {
      tsubexp_ = (tsubexp.ToFloat16() / static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(tsubexp) / static_cast<double>(value));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

inline TensorSubscriptExp &operator/(const float16 &value, const TensorSubscriptExp &tsubexp) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  if (tsubexp == 0) {
    MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(value) / static_cast<float>(tsubexp));
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_FLOAT16: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (static_cast<double>(value) / static_cast<double>(tsubexp));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

inline TensorSubscriptExp &operator/(const TensorSubscript &tsub, const TensorSubscriptExp &tsubexp) {
  if (tsubexp == 0) {
    MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp);
  }
  return TensorSubscriptExp(tsub) / tsubexp;
}

inline TensorSubscriptExp &operator/(const TensorSubscriptExp &tsubexp, const TensorSubscript &tsub) {
  return tsubexp / TensorSubscriptExp(tsub);
}

inline TensorSubscriptExp &operator/(const TensorSubscriptExp &tsubexp1, const TensorSubscriptExp &tsubexp2) {
  if (tsubexp1.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp1);
  }
  if (tsubexp2.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp2);
  }
  if (tsubexp2 == 0) {
    MS_LOG(ERROR) << "Divisor value can not be 0. The return value of 'operator/' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp2);
  }
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 / static_cast<int32_t>(tsubexp2);
    }
    case DataType::DE_UINT32: {
      return tsubexp1 / static_cast<uint32_t>(tsubexp2);
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 / static_cast<float>(tsubexp2);
    }
    case DataType::DE_BOOL: {
      return tsubexp1 / static_cast<bool>(tsubexp2);
    }
    case DataType::DE_INT8: {
      return tsubexp1 / static_cast<int8_t>(tsubexp2);
    }
    case DataType::DE_UINT8: {
      return tsubexp1 / static_cast<uint8_t>(tsubexp2);
    }
    case DataType::DE_INT16: {
      return tsubexp1 / static_cast<int16_t>(tsubexp2);
    }
    case DataType::DE_UINT16: {
      return tsubexp1 / static_cast<uint16_t>(tsubexp2);
    }
    case DataType::DE_INT64: {
      return tsubexp1 / static_cast<int64_t>(tsubexp2);
    }
    case DataType::DE_UINT64: {
      return tsubexp1 / static_cast<uint64_t>(tsubexp2);
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 / tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 / static_cast<double>(tsubexp2);
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return const_cast<TensorSubscriptExp &>(tsubexp1);
    }
  }
}
}  // namespace dataset
}  // namespace mindspore

using DataType = mindspore::dataset::DataType;
using TensorSubscript = mindspore::dataset::TensorSubscript;
using TensorSubscriptExp = mindspore::dataset::TensorSubscriptExp;

/// math functions for TensorSubscript
inline TensorSubscriptExp abs(const TensorSubscriptExp &tsubexp);

inline TensorSubscriptExp abs(const TensorSubscript &tsub) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'abs()' is meaningless.";
    return TensorSubscriptExp(tsub);
  }
  return abs(TensorSubscriptExp(tsub));
}

inline TensorSubscriptExp abs(const TensorSubscriptExp &tsubexp) {
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'abs()' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = abs(static_cast<int32_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT32: {
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = abs(static_cast<float>(tsubexp));
      break;
    }
    case DataType::DE_BOOL: {
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = abs(static_cast<int8_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT8: {
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = abs(static_cast<int16_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT16: {
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = abs(static_cast<int64_t>(tsubexp));
      break;
    }
    case DataType::DE_UINT64: {
      break;
    }
    case DataType::DE_FLOAT16: {
      tsubexp_ = abs(tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = abs(static_cast<double>(tsubexp));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_CORE_TENSOR_SUBSCRIPT_H_
