/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_CORE_TENSOR_SUBSCRIPT_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_CORE_TENSOR_SUBSCRIPT_

#include <iostream>
#include <string>
#include <vector>
#include <cmath>

#include "minddata/dataset/core/data_type.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/util/log_adapter.h"
#include "mindspore/core/base/float16.h"

namespace mindspore {
namespace dataset {

class TensorSubscriptExp;

class TensorSubscript {
 public:
  friend class TensorSubscriptExp;

  TensorSubscript() = delete;

  ~TensorSubscript() = default;

  TensorSubscript(unsigned char *data_, const TensorShape &shape, const DataType &type, const int index) {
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
  float16 ToFloat16() const { return float16(float(*this)); }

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

  TensorSubscriptExp(const TensorSubscript &tsub);

  ~TensorSubscriptExp() {
    if (ptr_ != nullptr) delete[] ptr_;
  }

  template <typename T>
  operator T() const;

  DataType::Type GetType() const { return DataType::Type(type_); }

  /// data is not allocated yet
  bool isEmpty() const { return ptr_ == nullptr; }

  /// convert to float16
  float16 ToFloat16() const { return float16(float(*this)); }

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
      item = static_cast<T>(*(reinterpret_cast<float16 *>(ptr_) + index));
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
      *this = (int32_t)tsub;
      break;
    }
    case DataType::DE_UINT32: {
      *this = (uint32_t)tsub;
      break;
    }
    case DataType::DE_FLOAT32: {
      *this = (float)tsub;
      break;
    }
    case DataType::DE_BOOL: {
      *this = (bool)tsub;
      break;
    }
    case DataType::DE_INT8: {
      *this = (int8_t)tsub;
      break;
    }
    case DataType::DE_UINT8: {
      *this = (uint8_t)tsub;
      break;
    }
    case DataType::DE_INT16: {
      *this = (int16_t)tsub;
      break;
    }
    case DataType::DE_UINT16: {
      *this = (uint16_t)tsub;
      break;
    }
    case DataType::DE_INT64: {
      *this = (int64_t)tsub;
      break;
    }
    case DataType::DE_UINT64: {
      *this = (uint64_t)tsub;
      break;
    }
    case DataType::DE_FLOAT16: {
      *this = tsub.ToFloat16();
      break;
    }
    case DataType::DE_FLOAT64: {
      *this = (double)tsub;
      break;
    }
    case DataType::DE_BYTES: {
      *this = (unsigned char)tsub;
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
      *this = (int32_t)tsubexp;
      break;
    }
    case DataType::DE_UINT32: {
      *this = (uint32_t)tsubexp;
      break;
    }
    case DataType::DE_FLOAT32: {
      *this = (float)tsubexp;
      break;
    }
    case DataType::DE_BOOL: {
      *this = (bool)tsubexp;
      break;
    }
    case DataType::DE_INT8: {
      *this = (int8_t)tsubexp;
      break;
    }
    case DataType::DE_UINT8: {
      *this = (uint8_t)tsubexp;
      break;
    }
    case DataType::DE_INT16: {
      *this = (int16_t)tsubexp;
      break;
    }
    case DataType::DE_UINT16: {
      *this = (uint16_t)tsubexp;
      break;
    }
    case DataType::DE_INT64: {
      *this = (int64_t)tsubexp;
      break;
    }
    case DataType::DE_UINT64: {
      *this = (uint64_t)tsubexp;
      break;
    }
    case DataType::DE_FLOAT16: {
      *this = tsubexp.ToFloat16();
      break;
    }
    case DataType::DE_FLOAT64: {
      *this = (double)tsubexp;
      break;
    }
    case DataType::DE_BYTES: {
      *this = (unsigned char)tsubexp;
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
      output << (int32_t)tsub;
      break;
    }
    case DataType::DE_UINT32: {
      output << (uint32_t)tsub;
      break;
    }
    case DataType::DE_FLOAT32: {
      output << (float)tsub;
      break;
    }
    case DataType::DE_BOOL: {
      output << (bool)tsub;
      break;
    }
    case DataType::DE_INT8: {
      output << (int8_t)tsub;
      break;
    }
    case DataType::DE_UINT8: {
      output << (uint8_t)tsub;
      break;
    }
    case DataType::DE_INT16: {
      output << (int16_t)tsub;
      break;
    }
    case DataType::DE_UINT16: {
      output << (uint16_t)tsub;
      break;
    }
    case DataType::DE_INT64: {
      output << (int64_t)tsub;
      break;
    }
    case DataType::DE_UINT64: {
      output << (uint64_t)tsub;
      break;
    }
    case DataType::DE_FLOAT16: {
      output << tsub.ToFloat16();
      break;
    }
    case DataType::DE_FLOAT64: {
      output << (double)tsub;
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
  return TensorSubscriptExp(tsub) / value;
}

template <typename T>
inline TensorSubscriptExp operator/(const T &value, const TensorSubscript &tsub) {
  if (tsub.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return TensorSubscriptExp(tsub);
  }
  return value / TensorSubscriptExp(tsub);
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
  return TensorSubscriptExp(tsub1) / TensorSubscriptExp(tsub2);
}

/////////////////////
inline TensorSubscriptExp::TensorSubscriptExp(const TensorSubscript &tsub) {
  if (tsub.isEmpty()) return;
  uint8_t bsize = tsub.type_.SizeInBytes();
  ptr_ = new unsigned char[bsize];
  memset(ptr_, 0, bsize);
  dsize_t index = tsub.calculate();
  unsigned char *item = tsub.ptr_ + index * bsize;
  for (int8_t i = 0; i < bsize; i++) ptr_[i] = item[i];
  type_ = DataType(tsub.GetType());
}

inline TensorSubscriptExp::TensorSubscriptExp(const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty()) return;
  uint8_t bsize = tsubexp.type_.SizeInBytes();
  ptr_ = new unsigned char[bsize];
  memset(ptr_, 0, bsize);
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
      typeid(T) == typeid(float) || typeid(T) == typeid(double))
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
      return comEqual((int32_t)tsubexp, value);
    }
    case DataType::DE_UINT32: {
      return comEqual((uint32_t)tsubexp, value);
    }
    case DataType::DE_FLOAT32: {
      return comEqual((float)tsubexp, value);
    }
    case DataType::DE_BOOL: {
      return comEqual((bool)tsubexp, value);
    }
    case DataType::DE_INT8: {
      return comEqual((int8_t)tsubexp, value);
    }
    case DataType::DE_UINT8: {
      return comEqual((uint8_t)tsubexp, value);
    }
    case DataType::DE_INT16: {
      return comEqual((int16_t)tsubexp, value);
    }
    case DataType::DE_UINT16: {
      return comEqual((uint16_t)tsubexp, value);
    }
    case DataType::DE_INT64: {
      return comEqual((int64_t)tsubexp, value);
    }
    case DataType::DE_UINT64: {
      return comEqual((int64_t)tsubexp, value);
    }
    case DataType::DE_FLOAT16: {
      return comEqual(tsubexp.ToFloat16(), value);
    }
    case DataType::DE_FLOAT64: {
      return comEqual((double)tsubexp, value);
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
      return tsubexp1 == (int32_t)tsubexp2;
    }
    case DataType::DE_UINT32: {
      return tsubexp1 == (uint32_t)tsubexp2;
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 == (float)tsubexp2;
    }
    case DataType::DE_BOOL: {
      return tsubexp1 == (bool)tsubexp2;
    }
    case DataType::DE_INT8: {
      return tsubexp1 == (int8_t)tsubexp2;
    }
    case DataType::DE_UINT8: {
      return tsubexp1 == (uint8_t)tsubexp2;
    }
    case DataType::DE_INT16: {
      return tsubexp1 == (int16_t)tsubexp2;
    }
    case DataType::DE_UINT16: {
      return tsubexp1 == (uint16_t)tsubexp2;
    }
    case DataType::DE_INT64: {
      return tsubexp1 == (int64_t)tsubexp2;
    }
    case DataType::DE_UINT64: {
      return tsubexp1 == (uint64_t)tsubexp2;
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 == tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 == (double)tsubexp2;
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
      return comLess((int32_t)tsubexp, value);
    }
    case DataType::DE_UINT32: {
      return comLess((uint32_t)tsubexp, value);
    }
    case DataType::DE_FLOAT32: {
      return comLess((float)tsubexp, value);
    }
    case DataType::DE_BOOL: {
      return comLess((bool)tsubexp, value);
    }
    case DataType::DE_INT8: {
      return comLess((int8_t)tsubexp, value);
    }
    case DataType::DE_UINT8: {
      return comLess((uint8_t)tsubexp, value);
    }
    case DataType::DE_INT16: {
      return comLess((int16_t)tsubexp, value);
    }
    case DataType::DE_UINT16: {
      return comLess((uint16_t)tsubexp, value);
    }
    case DataType::DE_INT64: {
      return comLess((int64_t)tsubexp, value);
    }
    case DataType::DE_UINT64: {
      return comLess((int64_t)tsubexp, value);
    }
    case DataType::DE_FLOAT16: {
      return comLess(tsubexp.ToFloat16(), value);
    }
    case DataType::DE_FLOAT64: {
      return comLess((double)tsubexp, value);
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
      return tsubexp1 < (int32_t)tsubexp2;
    }
    case DataType::DE_UINT32: {
      return tsubexp1 < (uint32_t)tsubexp2;
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 < (float)tsubexp2;
    }
    case DataType::DE_BOOL: {
      return tsubexp1 < (bool)tsubexp2;
    }
    case DataType::DE_INT8: {
      return tsubexp1 < (int8_t)tsubexp2;
    }
    case DataType::DE_UINT8: {
      return tsubexp1 < (uint8_t)tsubexp2;
    }
    case DataType::DE_INT16: {
      return tsubexp1 < (int16_t)tsubexp2;
    }
    case DataType::DE_UINT16: {
      return tsubexp1 < (uint16_t)tsubexp2;
    }
    case DataType::DE_INT64: {
      return tsubexp1 < (int64_t)tsubexp2;
    }
    case DataType::DE_UINT64: {
      return tsubexp1 < (uint64_t)tsubexp2;
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 < tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 < (double)tsubexp2;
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
      return comGreater((int32_t)tsubexp, value);
    }
    case DataType::DE_UINT32: {
      return comGreater((uint32_t)tsubexp, value);
    }
    case DataType::DE_FLOAT32: {
      return comGreater((float)tsubexp, value);
    }
    case DataType::DE_BOOL: {
      return comGreater((bool)tsubexp, value);
    }
    case DataType::DE_INT8: {
      return comGreater((int8_t)tsubexp, value);
    }
    case DataType::DE_UINT8: {
      return comGreater((uint8_t)tsubexp, value);
    }
    case DataType::DE_INT16: {
      return comGreater((int16_t)tsubexp, value);
    }
    case DataType::DE_UINT16: {
      return comGreater((uint16_t)tsubexp, value);
    }
    case DataType::DE_INT64: {
      return comGreater((int64_t)tsubexp, value);
    }
    case DataType::DE_UINT64: {
      return comGreater((int64_t)tsubexp, value);
    }
    case DataType::DE_FLOAT16: {
      return comGreater(tsubexp.ToFloat16(), value);
    }
    case DataType::DE_FLOAT64: {
      return comGreater((double)tsubexp, value);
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
      return tsubexp1 > (int32_t)tsubexp2;
    }
    case DataType::DE_UINT32: {
      return tsubexp1 > (uint32_t)tsubexp2;
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 > (float)tsubexp2;
    }
    case DataType::DE_BOOL: {
      return tsubexp1 > (bool)tsubexp2;
    }
    case DataType::DE_INT8: {
      return tsubexp1 > (int8_t)tsubexp2;
    }
    case DataType::DE_UINT8: {
      return tsubexp1 > (uint8_t)tsubexp2;
    }
    case DataType::DE_INT16: {
      return tsubexp1 > (int16_t)tsubexp2;
    }
    case DataType::DE_UINT16: {
      return tsubexp1 > (uint16_t)tsubexp2;
    }
    case DataType::DE_INT64: {
      return tsubexp1 > (int64_t)tsubexp2;
    }
    case DataType::DE_UINT64: {
      return tsubexp1 > (uint64_t)tsubexp2;
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 > tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 > (double)tsubexp2;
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
      return tsubexp1 <= (int32_t)tsubexp2;
    }
    case DataType::DE_UINT32: {
      return tsubexp1 <= (uint32_t)tsubexp2;
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 <= (float)tsubexp2;
    }
    case DataType::DE_BOOL: {
      return tsubexp1 <= (bool)tsubexp2;
    }
    case DataType::DE_INT8: {
      return tsubexp1 <= (int8_t)tsubexp2;
    }
    case DataType::DE_UINT8: {
      return tsubexp1 <= (uint8_t)tsubexp2;
    }
    case DataType::DE_INT16: {
      return tsubexp1 <= (int16_t)tsubexp2;
    }
    case DataType::DE_UINT16: {
      return tsubexp1 <= (uint16_t)tsubexp2;
    }
    case DataType::DE_INT64: {
      return tsubexp1 <= (int64_t)tsubexp2;
    }
    case DataType::DE_UINT64: {
      return tsubexp1 <= (uint64_t)tsubexp2;
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 <= tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 <= (double)tsubexp2;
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
      return tsubexp1 >= (int32_t)tsubexp2;
    }
    case DataType::DE_UINT32: {
      return tsubexp1 >= (uint32_t)tsubexp2;
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 >= (float)tsubexp2;
    }
    case DataType::DE_BOOL: {
      return tsubexp1 >= (bool)tsubexp2;
    }
    case DataType::DE_INT8: {
      return tsubexp1 >= (int8_t)tsubexp2;
    }
    case DataType::DE_UINT8: {
      return tsubexp1 >= (uint8_t)tsubexp2;
    }
    case DataType::DE_INT16: {
      return tsubexp1 >= (int16_t)tsubexp2;
    }
    case DataType::DE_UINT16: {
      return tsubexp1 >= (uint16_t)tsubexp2;
    }
    case DataType::DE_INT64: {
      return tsubexp1 >= (int64_t)tsubexp2;
    }
    case DataType::DE_UINT64: {
      return tsubexp1 >= (uint64_t)tsubexp2;
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 >= tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 >= (double)tsubexp2;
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
    delete[] ptr_;
    ptr_ = nullptr;
  }
  if (typeid(T) == typeid(bool)) {
    ptr_ = new unsigned char[1];
    *(reinterpret_cast<bool *>(ptr_)) = static_cast<bool>(value);
    type_ = DataType(DataType::DE_BOOL);
  } else if (typeid(T) == typeid(int8_t)) {
    ptr_ = new unsigned char[1];
    *(reinterpret_cast<int8_t *>(ptr_)) = static_cast<int8_t>(value);
    type_ = DataType(DataType::DE_INT8);
  } else if (typeid(T) == typeid(uint8_t)) {
    ptr_ = new unsigned char[1];
    *(reinterpret_cast<uint8_t *>(ptr_)) = static_cast<uint8_t>(value);
    type_ = DataType(DataType::DE_UINT8);
  } else if (typeid(T) == typeid(int16_t)) {
    ptr_ = new unsigned char[2];
    *(reinterpret_cast<int16_t *>(ptr_)) = static_cast<int16_t>(value);
    type_ = DataType(DataType::DE_INT16);
  } else if (typeid(T) == typeid(uint16_t)) {
    ptr_ = new unsigned char[2];
    *(reinterpret_cast<uint16_t *>(ptr_)) = static_cast<uint16_t>(value);
    type_ = DataType(DataType::DE_UINT16);
  } else if (typeid(T) == typeid(int32_t)) {
    ptr_ = new unsigned char[4];
    *(reinterpret_cast<int32_t *>(ptr_)) = static_cast<int32_t>(value);
    type_ = DataType(DataType::DE_INT32);
  } else if (typeid(T) == typeid(uint32_t)) {
    ptr_ = new unsigned char[4];
    *(reinterpret_cast<uint32_t *>(ptr_)) = static_cast<uint32_t>(value);
    type_ = DataType(DataType::DE_UINT32);
  } else if (typeid(T) == typeid(int64_t)) {
    ptr_ = new unsigned char[8];
    *(reinterpret_cast<int64_t *>(ptr_)) = static_cast<int64_t>(value);
    type_ = DataType(DataType::DE_INT64);
  } else if (typeid(T) == typeid(uint64_t)) {
    ptr_ = new unsigned char[8];
    *(reinterpret_cast<uint64_t *>(ptr_)) = static_cast<uint64_t>(value);
    type_ = DataType(DataType::DE_UINT64);
  } else if (typeid(T) == typeid(float16)) {
    ptr_ = new unsigned char[2];
    *(reinterpret_cast<float16 *>(ptr_)) = static_cast<float16>(value);
    type_ = DataType(DataType::DE_FLOAT16);
  } else if (typeid(T) == typeid(float)) {
    ptr_ = new unsigned char[4];
    *(reinterpret_cast<float *>(ptr_)) = static_cast<float>(value);
    type_ = DataType(DataType::DE_FLOAT32);
  } else if (typeid(T) == typeid(double)) {
    ptr_ = new unsigned char[8];
    *(reinterpret_cast<double *>(ptr_)) = static_cast<double>(value);
    type_ = DataType(DataType::DE_FLOAT64);
  } else if (typeid(T) == typeid(unsigned char)) {
    ptr_ = new unsigned char[1];
    *(reinterpret_cast<unsigned char *>(ptr_)) = static_cast<unsigned char>(value);
    type_ = DataType(DataType::DE_BYTES);
  } else
    type_ = DataType(DataType::DE_UNKNOWN);
}

/// operator <<
inline std::ostream &operator<<(std::ostream &output, const TensorSubscriptExp &tsubexp) {
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator<<' is meaningless.";
    return output;
  }
  switch (tsubexp.GetType()) {
    case DataType::DE_INT32: {
      output << (int32_t)tsubexp;
      break;
    }
    case DataType::DE_UINT32: {
      output << (uint32_t)tsubexp;
      break;
    }
    case DataType::DE_FLOAT32: {
      output << (float)tsubexp;
      break;
    }
    case DataType::DE_BOOL: {
      output << (bool)tsubexp;
      break;
    }
    case DataType::DE_INT8: {
      output << (int8_t)tsubexp;
      break;
    }
    case DataType::DE_UINT8: {
      output << (uint8_t)tsubexp;
      break;
    }
    case DataType::DE_INT16: {
      output << (int16_t)tsubexp;
      break;
    }
    case DataType::DE_UINT16: {
      output << (uint16_t)tsubexp;
      break;
    }
    case DataType::DE_INT64: {
      output << (int64_t)tsubexp;
      break;
    }
    case DataType::DE_UINT64: {
      output << (uint64_t)tsubexp;
      break;
    }
    case DataType::DE_FLOAT16: {
      output << tsubexp.ToFloat16();
      break;
    }
    case DataType::DE_FLOAT64: {
      output << (double)tsubexp;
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
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = ((int32_t)tsubexp + value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = ((uint32_t)tsubexp + value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = ((float)tsubexp + value);
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = ((bool)tsubexp + value);
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = ((int8_t)tsubexp + value);
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = ((uint8_t)tsubexp + value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = ((int16_t)tsubexp + value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = ((uint16_t)tsubexp + value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = ((int64_t)tsubexp + value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = ((uint64_t)tsubexp + value);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float))
        tsubexp_ = (static_cast<float>(item) + value);
      else if (typeid(T) == typeid(double))
        tsubexp_ = (static_cast<double>(item) + value);
      else
        tsubexp_ = (item + static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = ((double)tsubexp + value);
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator+' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (tsubexp.ToFloat16() + value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = ((float)tsubexp + static_cast<float>(value));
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
      tsubexp_ = ((double)tsubexp + static_cast<double>(value));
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
      return tsubexp1 + (int32_t)tsubexp2;
    }
    case DataType::DE_UINT32: {
      return tsubexp1 + (uint32_t)tsubexp2;
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 + (float)tsubexp2;
    }
    case DataType::DE_BOOL: {
      return tsubexp1 + (bool)tsubexp2;
    }
    case DataType::DE_INT8: {
      return tsubexp1 + (int8_t)tsubexp2;
    }
    case DataType::DE_UINT8: {
      return tsubexp1 + (uint8_t)tsubexp2;
    }
    case DataType::DE_INT16: {
      return tsubexp1 + (int16_t)tsubexp2;
    }
    case DataType::DE_UINT16: {
      return tsubexp1 + (uint16_t)tsubexp2;
    }
    case DataType::DE_INT64: {
      return tsubexp1 + (int64_t)tsubexp2;
    }
    case DataType::DE_UINT64: {
      return tsubexp1 + (uint64_t)tsubexp2;
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 + tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 + (double)tsubexp2;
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = ((int32_t)tsubexp - value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = ((uint32_t)tsubexp - value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = ((float)tsubexp - value);
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = ((bool)tsubexp - value);
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = ((int8_t)tsubexp - value);
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = ((uint8_t)tsubexp - value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = ((int16_t)tsubexp - value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = ((uint16_t)tsubexp - value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = ((int64_t)tsubexp - value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = ((uint64_t)tsubexp - value);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float))
        tsubexp_ = (static_cast<float>(item) - value);
      else if (typeid(T) == typeid(double))
        tsubexp_ = (static_cast<double>(item) - value);
      else
        tsubexp_ = (item - static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = ((double)tsubexp - value);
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (value - (int32_t)tsubexp);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (value - (uint32_t)tsubexp);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (value - (float)tsubexp);
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (value - (bool)tsubexp);
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (value - (int8_t)tsubexp);
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (value - (uint8_t)tsubexp);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (value - (int16_t)tsubexp);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (value - (uint16_t)tsubexp);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (value - (int64_t)tsubexp);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (value - (uint64_t)tsubexp);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float))
        tsubexp_ = (value - static_cast<float>(item));
      else if (typeid(T) == typeid(double))
        tsubexp_ = (value - static_cast<double>(item));
      else
        tsubexp_ = (static_cast<float16>(value) - item);
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (value - (double)tsubexp);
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (tsubexp.ToFloat16() - value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = ((float)tsubexp - static_cast<float>(value));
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
      tsubexp_ = ((double)tsubexp - static_cast<double>(value));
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator-' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (value - tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(value) - (float)tsubexp);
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
      tsubexp_ = (static_cast<double>(value) - (double)tsubexp);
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
      return tsubexp1 - (int32_t)tsubexp2;
    }
    case DataType::DE_UINT32: {
      return tsubexp1 - (uint32_t)tsubexp2;
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 - (float)tsubexp2;
    }
    case DataType::DE_BOOL: {
      return tsubexp1 - (bool)tsubexp2;
    }
    case DataType::DE_INT8: {
      return tsubexp1 - (int8_t)tsubexp2;
    }
    case DataType::DE_UINT8: {
      return tsubexp1 - (uint8_t)tsubexp2;
    }
    case DataType::DE_INT16: {
      return tsubexp1 - (int16_t)tsubexp2;
    }
    case DataType::DE_UINT16: {
      return tsubexp1 - (uint16_t)tsubexp2;
    }
    case DataType::DE_INT64: {
      return tsubexp1 - (int64_t)tsubexp2;
    }
    case DataType::DE_UINT64: {
      return tsubexp1 - (uint64_t)tsubexp2;
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 - tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 - (double)tsubexp2;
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator*' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = ((int32_t)tsubexp * value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = ((uint32_t)tsubexp * value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = ((float)tsubexp * value);

      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = ((bool)tsubexp * value);

      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = ((int8_t)tsubexp * value);

      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = ((uint8_t)tsubexp * value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = ((int16_t)tsubexp * value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = ((uint16_t)tsubexp * value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = ((int64_t)tsubexp * value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = ((uint64_t)tsubexp * value);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float))
        tsubexp_ = (static_cast<float>(item) * value);
      else if (typeid(T) == typeid(double))
        tsubexp_ = (static_cast<double>(item) * value);
      else
        tsubexp_ = (item * static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = ((double)tsubexp * value);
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator*' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (tsubexp.ToFloat16() * value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = ((float)tsubexp * static_cast<float>(value));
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
      tsubexp_ = ((double)tsubexp * static_cast<double>(value));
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
      return tsubexp1 * (int32_t)tsubexp2;
    }
    case DataType::DE_UINT32: {
      return tsubexp1 * (uint32_t)tsubexp2;
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 * (float)tsubexp2;
    }
    case DataType::DE_BOOL: {
      return tsubexp1 * (bool)tsubexp2;
    }
    case DataType::DE_INT8: {
      return tsubexp1 * (int8_t)tsubexp2;
    }
    case DataType::DE_UINT8: {
      return tsubexp1 * (uint8_t)tsubexp2;
    }
    case DataType::DE_INT16: {
      return tsubexp1 * (int16_t)tsubexp2;
    }
    case DataType::DE_UINT16: {
      return tsubexp1 * (uint16_t)tsubexp2;
    }
    case DataType::DE_INT64: {
      return tsubexp1 * (int64_t)tsubexp2;
    }
    case DataType::DE_UINT64: {
      return tsubexp1 * (uint64_t)tsubexp2;
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 * tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 * (double)tsubexp2;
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = ((int32_t)tsubexp / value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = ((uint32_t)tsubexp / value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = ((float)tsubexp / value);

      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = ((bool)tsubexp / value);

      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = ((int8_t)tsubexp / value);

      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = ((uint8_t)tsubexp / value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = ((int16_t)tsubexp / value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = ((uint16_t)tsubexp / value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = ((int64_t)tsubexp / value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = ((uint64_t)tsubexp / value);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float))
        tsubexp_ = (static_cast<float>(item) / value);
      else if (typeid(T) == typeid(double))
        tsubexp_ = (static_cast<double>(item) / value);
      else
        tsubexp_ = (item / static_cast<float16>(value));
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = ((double)tsubexp / value);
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (value / (int32_t)tsubexp);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (value / (uint32_t)tsubexp);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (value / (float)tsubexp);

      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (value / (bool)tsubexp);

      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (value / (int8_t)tsubexp);

      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (value / (uint8_t)tsubexp);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (value / (int16_t)tsubexp);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (value / (uint16_t)tsubexp);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (value / (int64_t)tsubexp);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (value / (uint64_t)tsubexp);
      break;
    }
    case DataType::DE_FLOAT16: {
      float16 item = tsubexp.ToFloat16();
      if (typeid(T) == typeid(float))
        tsubexp_ = (value / static_cast<float>(item));
      else if (typeid(T) == typeid(double))
        tsubexp_ = (value / static_cast<double>(item));
      else
        tsubexp_ = (static_cast<float16>(value) / item);
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = (value / (double)tsubexp);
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = ((float)tsubexp / static_cast<float>(value));
      break;
    }
    case DataType::DE_BOOL: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_UINT8: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_UINT16: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_UINT64: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_FLOAT16: {
      tsubexp_ = (tsubexp.ToFloat16() / value);
      break;
    }
    case DataType::DE_FLOAT64: {
      tsubexp_ = ((double)tsubexp / static_cast<double>(value));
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
  if (tsubexp_.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'operator/' is meaningless.";
    return tsubexp_;
  }
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_UINT32: {
      tsubexp_ = (value / tsubexp.ToFloat16());
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = (static_cast<float>(value) / (float)tsubexp);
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
      tsubexp_ = (static_cast<double>(value) / (double)tsubexp);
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
  switch (tsubexp2.GetType()) {
    case DataType::DE_INT32: {
      return tsubexp1 / (int32_t)tsubexp2;
    }
    case DataType::DE_UINT32: {
      return tsubexp1 / (uint32_t)tsubexp2;
    }
    case DataType::DE_FLOAT32: {
      return tsubexp1 / (float)tsubexp2;
    }
    case DataType::DE_BOOL: {
      return tsubexp1 / (bool)tsubexp2;
    }
    case DataType::DE_INT8: {
      return tsubexp1 / (int8_t)tsubexp2;
    }
    case DataType::DE_UINT8: {
      return tsubexp1 / (uint8_t)tsubexp2;
    }
    case DataType::DE_INT16: {
      return tsubexp1 / (int16_t)tsubexp2;
    }
    case DataType::DE_UINT16: {
      return tsubexp1 / (uint16_t)tsubexp2;
    }
    case DataType::DE_INT64: {
      return tsubexp1 / (int64_t)tsubexp2;
    }
    case DataType::DE_UINT64: {
      return tsubexp1 / (uint64_t)tsubexp2;
    }
    case DataType::DE_FLOAT16: {
      return tsubexp1 / tsubexp2.ToFloat16();
    }
    case DataType::DE_FLOAT64: {
      return tsubexp1 / (double)tsubexp2;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      return const_cast<TensorSubscriptExp &>(tsubexp1);
    }
  }
}

}  // namespace dataset
}  // namespace mindspore

using namespace mindspore::dataset;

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
  if (tsubexp.isEmpty()) {
    MS_LOG(ERROR) << "Data is not allocated yet. The return value of 'abs()' is meaningless.";
    return const_cast<TensorSubscriptExp &>(tsubexp);
  }
  TensorSubscriptExp &tsubexp_ = const_cast<TensorSubscriptExp &>(tsubexp);
  switch (tsubexp_.GetType()) {
    case DataType::DE_INT32: {
      tsubexp_ = abs(int32_t(tsubexp));
      break;
    }
    case DataType::DE_UINT32: {
      break;
    }
    case DataType::DE_FLOAT32: {
      tsubexp_ = abs(float(tsubexp));
      break;
    }
    case DataType::DE_BOOL: {
      break;
    }
    case DataType::DE_INT8: {
      tsubexp_ = abs(int8_t(tsubexp));
      break;
    }
    case DataType::DE_UINT8: {
      break;
    }
    case DataType::DE_INT16: {
      tsubexp_ = abs(int16_t(tsubexp));
      break;
    }
    case DataType::DE_UINT16: {
      break;
    }
    case DataType::DE_INT64: {
      tsubexp_ = abs(int64_t(tsubexp));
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
      tsubexp_ = abs(double(tsubexp));
      break;
    }
    default: {
      MS_LOG(ERROR) << "Data type is not compatible.";
      break;
    }
  }
  return tsubexp_;
}

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_CORE_TENSOR_SUBSCRIPT_
