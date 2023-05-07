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

#ifndef AICPU_OPS_COMMON_TYPES_H
#define AICPU_OPS_COMMON_TYPES_H

#include "unsupported/Eigen/CXX11/Tensor"
#include <vector>
#include "kernel_log.h"

namespace aicpu {
// Helper to define Tensor types given that the scalar is of type T.
template <typename T, int NDIMs = 1, typename IndexType = Eigen::DenseIndex>
struct TTypes {
  // Rank-<NDIMs> tensor of scalar type T.
  typedef Eigen::TensorMap<Eigen::Tensor<T, NDIMs, Eigen::RowMajor, IndexType>, Eigen::Aligned> Tensor;
  typedef Eigen::TensorMap<Eigen::Tensor<const T, NDIMs, Eigen::RowMajor, IndexType>, Eigen::Aligned> ConstTensor;

  // Unaligned Rank-<NDIMs> tensor of scalar type T.
  typedef Eigen::TensorMap<Eigen::Tensor<T, NDIMs, Eigen::RowMajor, IndexType> > UnalignedTensor;
  typedef Eigen::TensorMap<Eigen::Tensor<const T, NDIMs, Eigen::RowMajor, IndexType> > UnalignedConstTensor;

  typedef Eigen::TensorMap<Eigen::Tensor<T, NDIMs, Eigen::RowMajor, int>, Eigen::Aligned> Tensor32Bit;

  // Scalar tensor (implemented as a rank-0 tensor) of scalar type T.
  typedef Eigen::TensorMap<Eigen::TensorFixedSize<T, Eigen::Sizes<>, Eigen::RowMajor, IndexType>, Eigen::Aligned>
    Scalar;
  typedef Eigen::TensorMap<Eigen::TensorFixedSize<const T, Eigen::Sizes<>, Eigen::RowMajor, IndexType>, Eigen::Aligned>
    ConstScalar;

  // Unaligned Scalar tensor of scalar type T.
  typedef Eigen::TensorMap<Eigen::TensorFixedSize<T, Eigen::Sizes<>, Eigen::RowMajor, IndexType> > UnalignedScalar;
  typedef Eigen::TensorMap<Eigen::TensorFixedSize<const T, Eigen::Sizes<>, Eigen::RowMajor, IndexType> >
    UnalignedConstScalar;

  // Rank-1 tensor (vector) of scalar type T.
  typedef Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, IndexType>, Eigen::Aligned> Flat;
  typedef Eigen::TensorMap<Eigen::Tensor<const T, 1, Eigen::RowMajor, IndexType>, Eigen::Aligned> ConstFlat;
  typedef Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, IndexType>, Eigen::Aligned> Vec;
  typedef Eigen::TensorMap<Eigen::Tensor<const T, 1, Eigen::RowMajor, IndexType>, Eigen::Aligned> ConstVec;

  // Unaligned Rank-1 tensor (vector) of scalar type T.
  typedef Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, IndexType> > UnalignedFlat;
  typedef Eigen::TensorMap<Eigen::Tensor<const T, 1, Eigen::RowMajor, IndexType> > UnalignedConstFlat;
  typedef Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, IndexType> > UnalignedVec;
  typedef Eigen::TensorMap<Eigen::Tensor<const T, 1, Eigen::RowMajor, IndexType> > UnalignedConstVec;

  // Rank-2 tensor (matrix) of scalar type T.
  typedef Eigen::TensorMap<Eigen::Tensor<T, 2, Eigen::RowMajor, IndexType>, Eigen::Aligned> Matrix;
  typedef Eigen::TensorMap<Eigen::Tensor<const T, 2, Eigen::RowMajor, IndexType>, Eigen::Aligned> ConstMatrix;

  // Unaligned Rank-2 tensor (matrix) of scalar type T.
  typedef Eigen::TensorMap<Eigen::Tensor<T, 2, Eigen::RowMajor, IndexType> > UnalignedMatrix;
  typedef Eigen::TensorMap<Eigen::Tensor<const T, 2, Eigen::RowMajor, IndexType> > UnalignedConstMatrix;
};

typedef typename TTypes<float, 1>::Tensor32Bit::Index Index32;

template <typename DSizes>
Eigen::DSizes<Index32, DSizes::count> To32BitDims(const DSizes &in) {
  Eigen::DSizes<Index32, DSizes::count> out;
  for (int i = 0; i < DSizes::count; ++i) {
    out[i] = in[i];
  }
  return out;
}

template <typename TensorType>
typename TTypes<typename TensorType::Scalar, TensorType::NumIndices>::Tensor32Bit To32Bit(TensorType in) {
  typedef typename TTypes<typename TensorType::Scalar, TensorType::NumIndices>::Tensor32Bit RetType;
  return RetType(in.data(), To32BitDims(in.dimensions()));
}

class TensorShape_t {
 public:
  TensorShape_t() = default;
  TensorShape_t(std::vector<int64_t> shape) : shape_(shape) {}

  int dims() const { return shape_.size(); }

  int dim_size(int64_t index) const {
    if (index >= static_cast<int64_t>(shape_.size())) {
      AICPU_LOGE("shape_ size: %d, but index: %d", shape_.size(), index);
      return 0;
    }
    return shape_[index];
  }

  template <int NDIMs, typename IndexType>
  Eigen::DSizes<IndexType, NDIMs> AsEigenDSizesWithPadding() const {
    Eigen::DSizes<IndexType, NDIMs> dsizes;
    for (int d = 0; d < dims(); d++) {
      dsizes[d] = static_cast<IndexType>(dim_size(d));
    }
    for (int d = dims(); d < NDIMs; d++) {
      dsizes[d] = 1;
    }
    return dsizes;
  }

  template <int NDIMs, typename IndexType = Eigen::DenseIndex>
  Eigen::DSizes<IndexType, NDIMs> AsEigenDSizes() const {
    return AsEigenDSizesWithPadding<NDIMs, IndexType>();
  }

 private:
  std::vector<int64_t> shape_;
};

class Tensor_t {
 public:
  Tensor_t() = default;
  Tensor_t(uintptr_t data) : data_(data) {}
  Tensor_t(uintptr_t data, std::vector<int64_t> shape) : data_(data), shape_(shape), tensor_shape_(shape) {}

  size_t dims() { return shape_.size(); }
  int64_t dim_size(int64_t index) {
    if (index >= static_cast<int64_t>(shape_.size())) {
      AICPU_LOGE("shape_.size(): %d, but index: %d", shape_.size(), index);
      return 0;
    }
    return shape_[index];
  }

  template <typename T>
  typename TTypes<T>::Vec vec() {
    return tensor<T, 1>();
  }

  template <typename T>
  typename TTypes<T>::Matrix matrix() {
    return tensor<T, 2>();
  }

  template <typename T>
  typename TTypes<T>::ConstMatrix matrix() const {
    return tensor<T, 2>();
  }

  template <typename T, size_t NDIMs>
  typename TTypes<T, NDIMs>::Tensor tensor() {
    return typename TTypes<T, NDIMs>::Tensor(reinterpret_cast<T *>(data_), shape().AsEigenDSizes<NDIMs>());
  }

  template <typename T, size_t NDIMs>
  typename TTypes<T, NDIMs>::ConstTensor tensor() const {
    return typename TTypes<T, NDIMs>::ConstTensor(reinterpret_cast<const T *>(data_), shape().AsEigenDSizes<NDIMs>());
  }

  TensorShape_t shape() const { return tensor_shape_; }

  int NumElements() {
    int res = 1;
    for (auto &val : shape_) {
      res *= val;
    }
    return res;
  }

 private:
  uintptr_t data_;
  std::vector<int64_t> shape_;
  TensorShape_t tensor_shape_;
};
}  // namespace aicpu
#endif  // AICPU_OPS_COMMON_TYPES_H
