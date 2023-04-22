/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITH WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/broadcast_opt_impl.cuh"
#include <math.h>
#include <vector>
#include "include/cuda_fp16.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementswise_op_impl.cuh"

struct BinaryBroadcastStrideInfo {
  size_t input0_stride[8];
  size_t input1_stride[8];
  size_t output_stride[8];
};


template <typename T, size_t VecSize>
struct alignas(sizeof(T) * VecSize) AlignVec {
  T data[VecSize];
};

template <BinaryOpType op, typename IN0, typename IN1, typename OUT, size_t vec0_size, size_t vec1_size>
__global__ void BinaryBroadcastCuda(size_t dim_size, size_t output_num, BinaryBroadcastStrideInfo strides, IN0 *input0,
                                    IN1 *input1, OUT *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < output_num; pos += blockDim.x * gridDim.x) {
    constexpr size_t out_vec_size = vec0_size > vec1_size ? vec0_size : vec1_size;
    AlignVec<OUT, out_vec_size> *out_vec_data = reinterpret_cast<AlignVec<OUT, out_vec_size> *>(output);
    const AlignVec<IN0, vec0_size> *inp0_vec_data = reinterpret_cast<const AlignVec<IN0, vec0_size> *>(input0);
    const AlignVec<IN1, vec1_size> *inp1_vec_data = reinterpret_cast<const AlignVec<IN1, vec1_size> *>(input1);
    int64_t cur_out_idx = 0;
    size_t cur_pos = pos;
    for (int idx = 0; idx < dim_size; ++idx) {
      cur_out_idx = cur_pos / strides.output_stride[idx];
      inp0_vec_data += cur_out_idx * strides.input0_stride[idx];
      inp1_vec_data += cur_out_idx * strides.input1_stride[idx];
      cur_pos -= cur_out_idx * strides.output_stride[idx];
    }
    AlignVec<IN0, vec0_size> cur_in0_vec = inp0_vec_data[0];
    AlignVec<IN1, vec1_size> cur_in1_vec = inp1_vec_data[0];
    AlignVec<OUT, out_vec_size> cur_out_vec;
#pragma unroll
    for (size_t idx = 0; idx < out_vec_size; ++idx) {
      const IN0 inp0_val = (vec0_size == out_vec_size) ? cur_in0_vec.data[idx] : cur_in0_vec.data[0];
      const IN1 inp1_val = (vec1_size == out_vec_size) ? cur_in1_vec.data[idx] : cur_in1_vec.data[0];
      cur_out_vec.data[idx] = BinaryFunc<op, IN0, IN1, OUT>()(inp0_val, inp1_val);
    }
    out_vec_data[pos] = cur_out_vec;
  }
}
constexpr size_t MaxVecSize = 4;

template <typename T>
bool IsVectorized(const size_t vec_size, const int64_t dim_val, const void *ptr) {
  return (dim_val % vec_size == 0) && (reinterpret_cast<std::uintptr_t>(ptr) % (vec_size * sizeof(T)) == 0);
}

template <size_t max_vec_size, typename IN0, typename IN1, typename OUT>
size_t GetVecSize(const int64_t inp0_dim_val, const IN0 *inp0, const int64_t inp1_dim_val, const IN1 *inp1, OUT *out) {
  auto out_ptr = reinterpret_cast<std::uintptr_t>(out);
  bool inp0_supported = (inp0_dim_val == 1) || IsVectorized<IN0>(max_vec_size, inp0_dim_val, inp0);
  bool inp1_supported = (inp1_dim_val == 1) || IsVectorized<IN1>(max_vec_size, inp1_dim_val, inp1);
  if (inp0_supported && inp1_supported && (out_ptr % (max_vec_size * sizeof(OUT))) == 0) {
    return max_vec_size;
  }
  return 1;
}

template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
cudaError_t BinaryBroadcast(const std::vector<int64_t> &inp0_shape, const std::vector<int64_t> &inp1_shape,
                            const std::vector<int64_t> &out_shape, IN0 *input0, IN1 *input1, OUT *output,
                            size_t device_id, cudaStream_t cuda_stream) {
  const size_t dim_size = out_shape.size();
  BinaryBroadcastStrideInfo strides;
  size_t out_vec_size =
    GetVecSize<MaxVecSize, IN0, IN1, OUT>(inp0_shape[dim_size - 1], input0, inp1_shape[dim_size - 1], input1, output);
  size_t vec0_size = (inp0_shape[dim_size - 1] == 1) ? 1 : out_vec_size;
  size_t vec1_size = (inp1_shape[dim_size - 1] == 1) ? 1 : out_vec_size;
  size_t output_num = out_shape.back() / out_vec_size;
  strides.input0_stride[dim_size - 1] = 1;
  strides.input1_stride[dim_size - 1] = 1;
  strides.output_stride[dim_size - 1] = 1;
  if (dim_size >= 2) {
    strides.input0_stride[dim_size - 2] = inp0_shape.back() / vec0_size;
    strides.input1_stride[dim_size - 2] = inp1_shape.back() / vec1_size;
    strides.output_stride[dim_size - 2] = out_shape.back() / out_vec_size;
    output_num *= out_shape[dim_size - 2];
    for (int64_t idx = dim_size - 3; idx >= 0; --idx) {
      strides.output_stride[idx] = out_shape[idx + 1] * strides.output_stride[idx + 1];
      strides.input0_stride[idx] = inp0_shape[idx + 1] * strides.input0_stride[idx + 1];
      strides.input1_stride[idx] = inp1_shape[idx + 1] * strides.input1_stride[idx + 1];
      output_num *= out_shape[idx];
    }
  }
  for (size_t idx = 0; idx < dim_size; ++idx) {
    strides.input0_stride[idx] = (inp0_shape[idx] == 1) ? 0 : strides.input0_stride[idx];
    strides.input1_stride[idx] = (inp1_shape[idx] == 1) ? 0 : strides.input1_stride[idx];
  }

  size_t thread_num = output_num > 1024 ? 1024 : output_num;
  if (vec0_size == 1 && vec1_size == 1) {
    BinaryBroadcastCuda<op, IN0, IN1, OUT, 1, 1>
      <<<CUDA_BLOCKS_CAL(device_id, output_num, thread_num), thread_num, 0, cuda_stream>>>(
        dim_size, output_num, strides, input0, input1, output);
  } else if (vec0_size == 1 && vec1_size == MaxVecSize) {
    BinaryBroadcastCuda<op, IN0, IN1, OUT, 1, MaxVecSize>
      <<<CUDA_BLOCKS_CAL(device_id, output_num, thread_num), thread_num, 0, cuda_stream>>>(
        dim_size, output_num, strides, input0, input1, output);
  } else if (vec0_size == MaxVecSize && vec1_size == 1) {
    BinaryBroadcastCuda<op, IN0, IN1, OUT, MaxVecSize, 1>
      <<<CUDA_BLOCKS_CAL(device_id, output_num, thread_num), thread_num, 0, cuda_stream>>>(
        dim_size, output_num, strides, input0, input1, output);
  } else if (vec0_size == MaxVecSize && vec1_size == MaxVecSize) {
    BinaryBroadcastCuda<op, IN0, IN1, OUT, MaxVecSize, MaxVecSize>
      <<<CUDA_BLOCKS_CAL(device_id, output_num, thread_num), thread_num, 0, cuda_stream>>>(
        dim_size, output_num, strides, input0, input1, output);
  }
  CHECK_CUDA_LAUNCH_SUCCESS();
}

template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
cudaError_t BinaryElementwise(const IN0 *input0, const IN1 *input1, OUT *output, const size_t count,
                              cudaStream_t cuda_stream) {
  BinaryFunc<op, IN0, IN1, OUT> functor;
  return cuda::elementwise::Binary(functor, (uint)(count), output, input0, input1, cuda_stream);
}

template <size_t vec_size, BinaryOpType op, typename IN0, typename IN1, typename OUT>
__global__ void BinaryWithLftScalarDoApply(size_t vec_nums, OUT *out, const IN0 *scalar_adr, const IN1 *vec_addr,
                                           size_t tail_nums) {
  const size_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  IN0 scalar = scalar_adr[0];
  AlignVec<OUT, vec_size> *vec_out = reinterpret_cast<AlignVec<OUT, vec_size> *>(out);
  const AlignVec<IN1, vec_size> *vec_in = reinterpret_cast<const AlignVec<IN1, vec_size> *>(vec_addr);
  AlignVec<OUT, vec_size> vec_res;
  for (size_t i = global_tid; i < vec_nums; i += blockDim.x * gridDim.x) {
#pragma unroll
    for (size_t j = 0; j < vec_size; ++j) {
      vec_res.data[j] = BinaryFunc<op, IN0, IN1, OUT>()(scalar, vec_in[i].data[j]);
    }
    vec_out[i] = vec_res;
  }
  if (global_tid < tail_nums) {
    size_t offset = vec_nums * vec_size;
    out[global_tid + offset] = BinaryFunc<op, IN0, IN1, OUT>()(scalar, vec_addr[global_tid + offset]);
  }
}

template <size_t vec_size, BinaryOpType op, typename IN0, typename IN1, typename OUT>
__global__ void BinaryWithRhtScalarDoApply(size_t vec_nums, OUT *out, const IN0 *vec_addr, const IN1 *scalar_adr,
                                           size_t tail_nums) {
  const size_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  IN1 scalar = scalar_adr[0];
  AlignVec<OUT, vec_size> *vec_out = reinterpret_cast<AlignVec<OUT, vec_size> *>(out);
  const AlignVec<IN0, vec_size> *vec_in = reinterpret_cast<const AlignVec<IN0, vec_size> *>(vec_addr);
  AlignVec<OUT, vec_size> vec_res;
  for (size_t i = global_tid; i < vec_nums; i += blockDim.x * gridDim.x) {
#pragma unroll
    for (size_t j = 0; j < vec_size; ++j) {
      vec_res.data[j] = BinaryFunc<op, IN0, IN1, OUT>()(vec_in[i].data[j], scalar);
    }
    vec_out[i] = vec_res;
  }
  if (global_tid < tail_nums) {
    size_t offset = vec_nums * vec_size;
    out[global_tid + offset] = BinaryFunc<op, IN0, IN1, OUT>()(vec_addr[global_tid + offset], scalar);
  }
}
template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
cudaError_t BinaryBroadcastWithLftScalar(size_t nums, OUT *out, const IN0 *scalar_in, const IN1 *vec_in,
                                         size_t device_id, cudaStream_t stream) {
  size_t vec_size = GetVecSize<MaxVecSize, IN0, IN1, OUT>(static_cast<int64_t>(1), scalar_in, nums, vec_in, out);
  const size_t vec_nums = nums / vec_size;
  const size_t tail_offset = vec_nums * vec_size;
  const size_t tail_nums = nums - tail_offset;
  size_t thread_num = vec_nums > 512 ? 512 : vec_nums;
  if (vec_size == MaxVecSize) {
    BinaryWithLftScalarDoApply<MaxVecSize, op, IN0, IN1, OUT>
      <<<CUDA_BLOCKS_CAL(device_id, vec_nums, thread_num), thread_num, 0, stream>>>(vec_nums, out, scalar_in, vec_in,
                                                                                    tail_nums);
  } else {
    BinaryWithLftScalarDoApply<1, op, IN0, IN1, OUT>
      <<<CUDA_BLOCKS_CAL(device_id, vec_nums, thread_num), thread_num, 0, stream>>>(vec_nums, out, scalar_in, vec_in,
                                                                                    tail_nums);
  }
  CHECK_CUDA_LAUNCH_SUCCESS();
}

template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
cudaError_t BinaryBroadcastWithRhtScalar(size_t nums, OUT *out, const IN0 *vec_in, const IN1 *scalar_in,
                                         size_t device_id, cudaStream_t stream) {
  size_t vec_size =
    GetVecSize<MaxVecSize, IN0, IN1, OUT>(static_cast<int64_t>(nums), vec_in, static_cast<int64_t>(1), scalar_in, out);
  const size_t vec_nums = nums / vec_size;
  const size_t tail_offset = vec_nums * vec_size;
  const size_t tail_nums = nums - tail_offset;
  size_t thread_num = vec_nums > 512 ? 512 : vec_nums;
  if (vec_size == MaxVecSize) {
    BinaryWithRhtScalarDoApply<MaxVecSize, op, IN0, IN1, OUT>
      <<<CUDA_BLOCKS_CAL(device_id, vec_nums, thread_num), thread_num, 0, stream>>>(vec_nums, out, vec_in, scalar_in,
                                                                                    tail_nums);
  } else {
    BinaryWithRhtScalarDoApply<1, op, IN0, IN1, OUT>
      <<<CUDA_BLOCKS_CAL(device_id, vec_nums, thread_num), thread_num, 0, stream>>>(vec_nums, out, vec_in, scalar_in,
                                                                                    tail_nums);
  }
  CHECK_CUDA_LAUNCH_SUCCESS();
}
// broadcast_type: 0, (tensor, tensor) no broadcast; 1, (scalar, tensor) left scalar broadcast;
// 2, (tensor, scalar)  right scalar broadcast; 3, (tensor, tensor) all broadcast
template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
cudaError_t BinaryOpWithBroadcastCudaFunc(const BroadcastType broadcast_type, const size_t out_num,
                                          const std::vector<int64_t> &inp0_shape,
                                          const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape,
                                          IN0 *input0, IN1 *input1, OUT *output, size_t device_id,
                                          cudaStream_t cuda_stream) {
  cudaError_t ret = cudaSuccess;
  if (broadcast_type == BroadcastType::element_wise) {
    ret = BinaryElementwise<op, IN0, IN1, OUT>(input0, input1, output, out_num, cuda_stream);
  } else if (broadcast_type == BroadcastType::broadcast) {
    ret = BinaryBroadcast<op, IN0, IN1, OUT>(inp0_shape, inp1_shape, out_shape, input0, input1, output, device_id,
                                             cuda_stream);
  } else if (broadcast_type == BroadcastType::left_scalar) {
    ret = BinaryBroadcastWithLftScalar<op, IN0, IN1, OUT>(out_num, output, input0, input1, device_id, cuda_stream);
  } else {
    ret = BinaryBroadcastWithRhtScalar<op, IN0, IN1, OUT>(out_num, output, input0, input1, device_id, cuda_stream);
  }
  return ret;
}

#define REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(op)                                                                \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, double, double, double>(                      \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, double *input0, double *input1,     \
    double *output, size_t device_id, cudaStream_t cuda_stream);                                                       \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, float, float, float>(                         \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, float *input0, float *input1,       \
    float *output, size_t device_id, cudaStream_t cuda_stream);                                                        \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, half, half, half>(                            \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, half *input0, half *input1,         \
    half *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, bool, bool, bool>(                            \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, bool *input0, bool *input1,         \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int8_t, int8_t, int8_t>(                      \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, int8_t *input0, int8_t *input1,     \
    int8_t *output, size_t device_id, cudaStream_t cuda_stream);                                                       \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint8_t, uint8_t, uint8_t>(                   \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, uint8_t *input0, uint8_t *input1,   \
    uint8_t *output, size_t device_id, cudaStream_t cuda_stream);                                                      \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int16_t, int16_t, int16_t>(                   \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, int16_t *input0, int16_t *input1,   \
    int16_t *output, size_t device_id, cudaStream_t cuda_stream);                                                      \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint16_t, uint16_t, uint16_t>(                \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, uint16_t *input0, uint16_t *input1, \
    uint16_t *output, size_t device_id, cudaStream_t cuda_stream);                                                     \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int32_t, int32_t, int32_t>(                   \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, int32_t *input0, int32_t *input1,   \
    int32_t *output, size_t device_id, cudaStream_t cuda_stream);                                                      \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint32_t, uint32_t, uint32_t>(                \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, uint32_t *input0, uint32_t *input1, \
    uint32_t *output, size_t device_id, cudaStream_t cuda_stream);                                                     \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int64_t, int64_t, int64_t>(                   \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, int64_t *input0, int64_t *input1,   \
    int64_t *output, size_t device_id, cudaStream_t cuda_stream);                                                      \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint64_t, uint64_t, uint64_t>(                \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, uint64_t *input0, uint64_t *input1, \
    uint64_t *output, size_t device_id, cudaStream_t cuda_stream)

#define REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(op)                                                               \
  template CUDA_LIB_EXPORT cudaError_t                                                                              \
  BinaryOpWithBroadcastCudaFunc<op, Complex<float>, Complex<float>, Complex<float>>(                                \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,               \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, Complex<float> *input0,          \
    Complex<float> *input1, Complex<float> *output, size_t device_id, cudaStream_t cuda_stream);                    \
  template CUDA_LIB_EXPORT cudaError_t                                                                              \
  BinaryOpWithBroadcastCudaFunc<op, Complex<double>, Complex<double>, Complex<double>>(                             \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,               \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, Complex<double> *input0,         \
    Complex<double> *input1, Complex<double> *output, size_t device_id, cudaStream_t cuda_stream);                  \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, Complex<float>, float, Complex<float>>(    \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,               \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, Complex<float> *input0,          \
    float *input1, Complex<float> *output, size_t device_id, cudaStream_t cuda_stream);                             \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, float, Complex<float>, Complex<float>>(    \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,               \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, float *input0,                   \
    Complex<float> *input1, Complex<float> *output, size_t device_id, cudaStream_t cuda_stream);                    \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, double, Complex<double>, Complex<double>>( \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,               \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, double *input0,                  \
    Complex<double> *input1, Complex<double> *output, size_t device_id, cudaStream_t cuda_stream);                  \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, Complex<double>, double, Complex<double>>( \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,               \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, Complex<double> *input0,         \
    double *input1, Complex<double> *output, size_t device_id, cudaStream_t cuda_stream)

#define REGISTER_BINARY_OP_CUDA_FUNC_COMPARE_SAME_TYPE(op)                                                             \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, double, double, bool>(                        \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, double *input0, double *input1,     \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, float, float, bool>(                          \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, float *input0, float *input1,       \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, half, half, bool>(                            \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, half *input0, half *input1,         \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, bool, bool, bool>(                            \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, bool *input0, bool *input1,         \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int8_t, int8_t, bool>(                        \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, int8_t *input0, int8_t *input1,     \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint8_t, uint8_t, bool>(                      \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, uint8_t *input0, uint8_t *input1,   \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int16_t, int16_t, bool>(                      \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, int16_t *input0, int16_t *input1,   \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint16_t, uint16_t, bool>(                    \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, uint16_t *input0, uint16_t *input1, \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int32_t, int32_t, bool>(                      \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, int32_t *input0, int32_t *input1,   \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint32_t, uint32_t, bool>(                    \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, uint32_t *input0, uint32_t *input1, \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int64_t, int64_t, bool>(                      \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, int64_t *input0, int64_t *input1,   \
    bool *output, size_t device_id, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint64_t, uint64_t, bool>(                    \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,                  \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, uint64_t *input0, uint64_t *input1, \
    bool *output, size_t device_id, cudaStream_t cuda_stream)

// now only for complex op
#define REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX(op)                                                                   \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, float, float, Complex<float>>(            \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,              \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, float *input0, float *input1,   \
    Complex<float> *output, size_t device_id, cudaStream_t cuda_stream);                                           \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, double, double, Complex<double>>(         \
    const BroadcastType broadcast_type, const size_t out_num, const std::vector<int64_t> &inp0_shape,              \
    const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape, double *input0, double *input1, \
    Complex<double> *output, size_t device_id, cudaStream_t cuda_stream)

// only base type
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kAtan2);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kAbsGrad);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kBitwiseAnd);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kBitwiseOr);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kBitwiseXor);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kDivNoNan);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kFloorMod);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kFloorDiv);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kMod);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kMinimum);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kMaximum);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kTruncateDiv);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kTruncateMod);

// only compare op type
REGISTER_BINARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(BinaryOpType::kGreater);
REGISTER_BINARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(BinaryOpType::kLess);
REGISTER_BINARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(BinaryOpType::kEqual);
REGISTER_BINARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(BinaryOpType::kGreaterEqual);
REGISTER_BINARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(BinaryOpType::kLessEqual);
REGISTER_BINARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(BinaryOpType::kNotEqual);
REGISTER_BINARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(BinaryOpType::kLogicalAnd);
REGISTER_BINARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(BinaryOpType::kLogicalOr);

// base + complex type
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kAdd);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kAdd);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kSub);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kSub);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kMul);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kMul);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kDiv);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kDiv);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kRealDiv);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kRealDiv);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kMulNoNan);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kMulNoNan);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kPower);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kPower);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kXdivy);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kXdivy);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kXlogy);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kXlogy);
REGISTER_BINARY_OP_CUDA_FUNC_BASE_SAME_TYPE(BinaryOpType::kSquaredDifference);
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BinaryOpType::kSquaredDifference);
// Complex
REGISTER_BINARY_OP_CUDA_FUNC_COMPLEX(BinaryOpType::kComplex);
