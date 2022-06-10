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

#include "cum_minmax_impl.cuh"
#include <cub/cub.cuh>
#include <thrust/transform.h>
#include <thrust/functional.h>
#include <thrust/device_ptr.h>
#include <algorithm>
#include "include/cuda_fp16.h"

enum CumFuncType {
  CUMMIN_FALSE_FALSE = 0,
  CUMMIN_FALSE_TRUE,
  CUMMIN_TRUE_FALSE,
  CUMMIN_TRUE_TRUE,
  CUMMAX_FALSE_FALSE,
  CUMMAX_FALSE_TRUE,
  CUMMAX_TRUE_FALSE,
  CUMMAX_TRUE_TRUE,
  CUM_FUNC_INVALID_TYPE = 255
};

template <typename DataType>
__device__ bool IsNan(const DataType &x) {
  return isnan(x);
}

__device__ bool IsNan(const half &x) { return __hisnan(x); }

template <typename OP, typename Mapper>
struct BinaryOp {
  typedef typename OP::first_argument_type DataType;
  const DataType *input_ptr_;
  Mapper mapper_;
  OP op;

  BinaryOp(const DataType *input_ptr, Mapper mapper) : input_ptr_(input_ptr), mapper_(mapper) {}

  template <typename IndexType>
  __device__ IndexType operator()(const IndexType &lhs, const IndexType &rhs_transpose_idx) const {
    bool is_first;
    IndexType rhs, lhs_real_idx, rhs_real_idx;
    thrust::tie(is_first, rhs, lhs_real_idx, rhs_real_idx) = mapper_.get_by_binary_op(lhs, rhs_transpose_idx);
    if (is_first) {
      return rhs;
    }
    DataType lhs_value = input_ptr_[lhs_real_idx];
    DataType rhs_value = input_ptr_[rhs_real_idx];
    return IsNan(lhs_value) || op(lhs_value, rhs_value) ? lhs : rhs;
  }
};

// Inspired by cub library
template <typename IndexType, typename Mapper>
class CumOutputIterator {
 public:
  // Required iterator traits
  typedef CumOutputIterator self_type;
  typedef std::ptrdiff_t difference_type;
  typedef IndexType value_type;
  typedef IndexType *pointer;
  typedef IndexType &reference;

#if (THRUST_VERSION >= 100700)
  // Use Thrust's iterator categories so we can use these iterators in Thrust 1.7 (or newer) methods
  typedef
    typename thrust::detail::iterator_facade_category<thrust::any_system_tag, thrust::random_access_traversal_tag,
                                                      value_type,
                                                      reference>::type iterator_category;  ///< The iterator category
#else
  typedef std::random_access_iterator_tag iterator_category;  ///< The iterator category
#endif  // THRUST_VERSION

  __host__ __device__ CumOutputIterator(IndexType *ptr, Mapper mapper) : ptr_(ptr), mapper_(mapper) {}

  template <typename Distance>
  __host__ __device__ __forceinline__ reference operator[](Distance n) const {
    size_t real_idx = mapper_.get_by_iterator(static_cast<size_t>(n));
    return *(ptr_ + real_idx);
  }

  template <typename Distance>
  __host__ __device__ __forceinline__ self_type operator+(Distance n) const {
    return self_type(ptr_ + n, mapper_);
  }

 private:
  IndexType *ptr_;
  Mapper mapper_;
};

template <typename IndexType, bool HasOuter, bool HasInner>
struct Mapper {
  IndexType axis_inner_size_;
  IndexType axis_size_;
  IndexType inner_size_;

  Mapper(IndexType axis_size, IndexType inner_size)
      : axis_inner_size_(axis_size * inner_size), axis_size_(axis_size), inner_size_(inner_size) {}

  __host__ __device__ __forceinline__ IndexType get_by_iterator(IndexType n) const {
    //    if (!HasInner) {
    //      return n;
    //    } else if (!HasOuter) {
    //      IndexType row_idx = n / axis_size_;
    //      IndexType col_idx = n % axis_size_;
    //      return row_idx + col_idx * inner_size_;
    //    } else {
    //      IndexType row_col_idx = n % axis_inner_size_;
    //      IndexType batch_idx = n - row_col_idx;
    //      IndexType row_idx = row_col_idx / axis_size_;
    //      IndexType col_idx = row_col_idx % axis_size_;
    //      IndexType real_idx = batch_idx + row_idx + col_idx * inner_size_;
    //      return real_idx;
    //    }
    IndexType batch_idx = n / axis_size_;
    IndexType axis_idx = n - batch_idx * axis_size_;
    IndexType outer_idx = batch_idx / inner_size_;
    IndexType inner_idx = batch_idx - outer_idx * inner_size_;
    IndexType fix_part = outer_idx * axis_inner_size_ + inner_idx;
    IndexType real_idx = fix_part + axis_idx * inner_size_;
    return real_idx;
  }

  __host__ __device__ __forceinline__ thrust::tuple<bool, IndexType, IndexType, IndexType> get_by_binary_op(
    const IndexType &lhs, const IndexType &rhs_transpose_idx) const {
    //    if (!HasInner && !HasOuter) {
    //      return thrust::make_tuple(rhs_transpose_idx == 0, rhs_transpose_idx, lhs, rhs_transpose_idx);
    //    } else if (!HasInner) {
    //      IndexType row_idx = n / axis_size_;
    //      IndexType col_idx = n % axis_size_;
    //    }
    IndexType batch_idx = rhs_transpose_idx / axis_size_;
    IndexType axis_idx = rhs_transpose_idx - batch_idx * axis_size_;
    IndexType outer_idx = batch_idx / inner_size_;
    IndexType inner_idx = batch_idx - outer_idx * inner_size_;
    IndexType fix_part = outer_idx * axis_inner_size_ + inner_idx;
    IndexType lhs_idx = fix_part + lhs * inner_size_;
    IndexType rhs_idx = fix_part + axis_idx * inner_size_;
    return thrust::make_tuple(axis_idx == 0, axis_idx, lhs_idx, rhs_idx);
  }

  __host__ __device__ __forceinline__ IndexType get_by_kernel(IndexType tid, IndexType real_axis_idx) const {
    IndexType outer_idx = tid / axis_inner_size_;
    IndexType axis_inner_idx = tid % axis_inner_size_;
    IndexType inner_idx = axis_inner_idx % inner_size_;
    IndexType real_idx = outer_idx * axis_inner_idx + real_axis_idx * inner_size_ + inner_idx;
    return real_idx;
  }
};

template <typename DataType, typename IndexType, typename Mapper>
__global__ void GetMinMaxKernel(const DataType *input_ptr, const IndexType *index_ptr, DataType *value_ptr,
                                size_t element_size, Mapper mapper) {
  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < element_size; tid += blockDim.x * gridDim.x) {
    IndexType real_axis_idx = index_ptr[tid];
    IndexType real_idx = mapper.get_by_kernel(static_cast<IndexType>(tid), real_axis_idx);
    value_ptr[tid] = input_ptr[real_idx];
  }
}

CumFuncType GetFuncType(CumOpType cum_op_type, bool has_outer, bool has_inner) {
  int bit1 = 4 * int(cum_op_type);
  int bit2 = 2 * int(has_outer);
  int bit3 = 1 * int(has_inner);
  return CumFuncType(bit1 | bit2 | bit3);
}

template <typename DataType, typename IndexType>
void CumMinMax(CumOpType cum_op_type, const DataType *input_ptr, DataType *value_ptr, IndexType *index_ptr,
               size_t element_size, size_t axis_size, size_t inner_size, const uint32_t &device_id,
               cudaStream_t cuda_stream) {
  auto func_type = GetFuncType(cum_op_type, element_size == axis_size * inner_size, inner_size == 1);
  switch (func_type) {
#define PARAMS_CASE(FUNC_TYPE, OP, BOOL1, BOOL2)                                                                  \
  case FUNC_TYPE: {                                                                                               \
    void *d_temp_storage = nullptr;                                                                               \
    size_t temp_storage_bytes = 0;                                                                                \
    Mapper<IndexType, BOOL1, BOOL2> mapper(axis_size, inner_size);                                                \
    cub::CountingInputIterator<IndexType> count_iter(0);                                                          \
    CumOutputIterator<IndexType, decltype(mapper)> output_iter(index_ptr, mapper);                                \
    BinaryOp<OP<DataType>, decltype(mapper)> binary_op(input_ptr, mapper);                                        \
    cub::DeviceScan::InclusiveScan(nullptr, temp_storage_bytes, count_iter, output_iter, binary_op, element_size, \
                                   cuda_stream);                                                                  \
    (void)cudaMalloc(&d_temp_storage, temp_storage_bytes);                                                        \
    (void)cub::DeviceScan::InclusiveScan(d_temp_storage, temp_storage_bytes, count_iter, output_iter, binary_op,  \
                                         element_size, cuda_stream);                                              \
    GetMinMaxKernel<<<CUDA_BLOCKS(device_id, element_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(           \
      input_ptr, index_ptr, value_ptr, element_size, mapper);                                                     \
    (void)cudaFree(d_temp_storage);                                                                               \
  } break
    PARAMS_CASE(CUMMIN_FALSE_FALSE, thrust::less, false, false);
    PARAMS_CASE(CUMMIN_FALSE_TRUE, thrust::less, false, true);
    PARAMS_CASE(CUMMIN_TRUE_FALSE, thrust::less, true, false);
    PARAMS_CASE(CUMMIN_TRUE_TRUE, thrust::less, true, true);
    PARAMS_CASE(CUMMAX_FALSE_FALSE, thrust::greater, false, false);
    PARAMS_CASE(CUMMAX_FALSE_TRUE, thrust::greater, false, false);
    PARAMS_CASE(CUMMAX_TRUE_FALSE, thrust::greater, false, false);
    PARAMS_CASE(CUMMAX_TRUE_TRUE, thrust::greater, false, false);
#undef PARAMS_CASE
    case CUM_FUNC_INVALID_TYPE:
    default:
      break;
  }
}

template CUDA_LIB_EXPORT void CumMinMax<int8_t, int32_t>(CumOpType cum_op_type, const int8_t *input_ptr,
                                                         int8_t *value_ptr, int32_t *index_ptr, size_t element_size,
                                                         size_t axis_size, size_t inner_size, const uint32_t &device_id,
                                                         cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<int16_t, int32_t>(CumOpType cum_op_type, const int16_t *input_ptr,
                                                          int16_t *value_ptr, int32_t *index_ptr, size_t element_size,
                                                          size_t axis_size, size_t inner_size,
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<int32_t, int32_t>(CumOpType cum_op_type, const int32_t *input_ptr,
                                                          int32_t *value_ptr, int32_t *index_ptr, size_t element_size,
                                                          size_t axis_size, size_t inner_size,
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<int64_t, int32_t>(CumOpType cum_op_type, const int64_t *input_ptr,
                                                          int64_t *value_ptr, int32_t *index_ptr, size_t element_size,
                                                          size_t axis_size, size_t inner_size,
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<uint8_t, int32_t>(CumOpType cum_op_type, const uint8_t *input_ptr,
                                                          uint8_t *value_ptr, int32_t *index_ptr, size_t element_size,
                                                          size_t axis_size, size_t inner_size,
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<uint16_t, int32_t>(CumOpType cum_op_type, const uint16_t *input_ptr,
                                                           uint16_t *value_ptr, int32_t *index_ptr, size_t element_size,
                                                           size_t axis_size, size_t inner_size,
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<uint32_t, int32_t>(CumOpType cum_op_type, const uint32_t *input_ptr,
                                                           uint32_t *value_ptr, int32_t *index_ptr, size_t element_size,
                                                           size_t axis_size, size_t inner_size,
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<uint64_t, int32_t>(CumOpType cum_op_type, const uint64_t *input_ptr,
                                                           uint64_t *value_ptr, int32_t *index_ptr, size_t element_size,
                                                           size_t axis_size, size_t inner_size,
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<half, int32_t>(CumOpType cum_op_type, const half *input_ptr, half *value_ptr,
                                                       int32_t *index_ptr, size_t element_size, size_t axis_size,
                                                       size_t inner_size, const uint32_t &device_id,
                                                       cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<float, int32_t>(CumOpType cum_op_type, const float *input_ptr, float *value_ptr,
                                                        int32_t *index_ptr, size_t element_size, size_t axis_size,
                                                        size_t inner_size, const uint32_t &device_id,
                                                        cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<double, int32_t>(CumOpType cum_op_type, const double *input_ptr,
                                                         double *value_ptr, int32_t *index_ptr, size_t element_size,
                                                         size_t axis_size, size_t inner_size, const uint32_t &device_id,
                                                         cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<int8_t, int64_t>(CumOpType cum_op_type, const int8_t *input_ptr,
                                                         int8_t *value_ptr, int64_t *index_ptr, size_t element_size,
                                                         size_t axis_size, size_t inner_size, const uint32_t &device_id,
                                                         cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<int16_t, int64_t>(CumOpType cum_op_type, const int16_t *input_ptr,
                                                          int16_t *value_ptr, int64_t *index_ptr, size_t element_size,
                                                          size_t axis_size, size_t inner_size,
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<int32_t, int64_t>(CumOpType cum_op_type, const int32_t *input_ptr,
                                                          int32_t *value_ptr, int64_t *index_ptr, size_t element_size,
                                                          size_t axis_size, size_t inner_size,
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<int64_t, int64_t>(CumOpType cum_op_type, const int64_t *input_ptr,
                                                          int64_t *value_ptr, int64_t *index_ptr, size_t element_size,
                                                          size_t axis_size, size_t inner_size,
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<uint8_t, int64_t>(CumOpType cum_op_type, const uint8_t *input_ptr,
                                                          uint8_t *value_ptr, int64_t *index_ptr, size_t element_size,
                                                          size_t axis_size, size_t inner_size,
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<uint16_t, int64_t>(CumOpType cum_op_type, const uint16_t *input_ptr,
                                                           uint16_t *value_ptr, int64_t *index_ptr, size_t element_size,
                                                           size_t axis_size, size_t inner_size,
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<uint32_t, int64_t>(CumOpType cum_op_type, const uint32_t *input_ptr,
                                                           uint32_t *value_ptr, int64_t *index_ptr, size_t element_size,
                                                           size_t axis_size, size_t inner_size,
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<uint64_t, int64_t>(CumOpType cum_op_type, const uint64_t *input_ptr,
                                                           uint64_t *value_ptr, int64_t *index_ptr, size_t element_size,
                                                           size_t axis_size, size_t inner_size,
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<half, int64_t>(CumOpType cum_op_type, const half *input_ptr, half *value_ptr,
                                                       int64_t *index_ptr, size_t element_size, size_t axis_size,
                                                       size_t inner_size, const uint32_t &device_id,
                                                       cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<float, int64_t>(CumOpType cum_op_type, const float *input_ptr, float *value_ptr,
                                                        int64_t *index_ptr, size_t element_size, size_t axis_size,
                                                        size_t inner_size, const uint32_t &device_id,
                                                        cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CumMinMax<double, int64_t>(CumOpType cum_op_type, const double *input_ptr,
                                                         double *value_ptr, int64_t *index_ptr, size_t element_size,
                                                         size_t axis_size, size_t inner_size, const uint32_t &device_id,
                                                         cudaStream_t cuda_stream);
