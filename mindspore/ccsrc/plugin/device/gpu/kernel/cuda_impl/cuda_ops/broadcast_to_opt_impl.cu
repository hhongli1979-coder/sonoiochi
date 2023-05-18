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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/broadcast_to_opt_impl.cuh"
#include <math.h>
#include <vector>
#include "include/cuda_fp16.h"
struct UnaryBroadcastStrideInfo {
  size_t input_stride[8];
  size_t output_stride[8];
};
// vec
template <typename T>
__global__ void BroadcastToVecCuda(size_t dim_size, size_t output_num, UnaryBroadcastStrideInfo strides, T *input,
                                   T *output, size_t vec_size) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < output_num; pos += blockDim.x * gridDim.x) {
    int64_t cur_out_idx = 0;
    size_t cur_pos = pos;
    size_t inp_pos = 0;
    for (int idx = 0; idx < dim_size; ++idx) {
      cur_out_idx = cur_pos / strides.output_stride[idx];
      inp_pos += cur_out_idx * strides.input_stride[idx];
      cur_pos -= cur_out_idx * strides.output_stride[idx];
    }
    AlignVec<OUT, vec_size> *out_vec_data = reinterpret_cast<AlignVec<OUT, vec_size> *>(output);
    AlignVec<OUT, vec_size> cur_out_vec;
    T inp_val = input[inp_pos];
#pragma unroll
    for (size_t idx = 0; idx < vec_size; ++idx) {
      cur_out_vec.data[idx] = inp_val;
    }
    out_vec_data[pos] = cur_out_vec;
  }
}
// copy
template <typename T>
__global__ void BroadcastToCpyCuda(size_t dim_size, size_t output_num, UnaryBroadcastStrideInfo strides, T *input,
                                   T *output, size_t vec_size) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < output_num; pos += blockDim.x * gridDim.x) {
    int64_t cur_out_idx = 0;
    size_t cur_pos = pos;
    size_t inp_pos = 0;
    for (int idx = 0; idx < dim_size; ++idx) {
      cur_out_idx = cur_pos / strides.output_stride[idx];
      inp_pos += cur_out_idx * strides.input_stride[idx];
      cur_pos -= cur_out_idx * strides.output_stride[idx];
    }
    memcpy(output + pos, input + inp_pos, vec_size * sizeof(T));
  }
}

template <typename T>
cudaError_t BroadcastToOpt(const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, T *input,
                           T *output, size_t device_id, cudaStream_t cuda_stream) {
  const size_t dim_size = out_shape.size();
  UnaryBroadcastStrideInfo strides;
  size_t out_vec_size = 0;
  if (inp_shape.back() == 1) {
    if (out_shape.back() % 4 == 0) {
      out_vec_size = 4;
    } else if (out_shape.back() % 3 == 0) {
      out_vec_size = 3;
    } else if (out_shape.back() % 2 == 0) {
      out_vec_size = 2;
    } else {
      out_vec_size = 1;
    }
  } else {
    out_vec_size = inp_shape.back();
  }
  size_t inp_vec_size = inp_shape.back();
  size_t output_num = out_shape.back() / out_vec_size;
  strides.input0_stride[dim_size - 1] = 1;
  strides.output_stride[dim_size - 1] = 1;
  if (dim_size >= 2) {
    strides.input_stride[dim_size - 2] = inp_shape.back() / inp_vec_size;
    strides.output_stride[dim_size - 2] = out_shape.back() / out_vec_size;
    output_num *= out_shape[dim_size - 2];
    for (int64_t idx = dim_size - 3; idx >= 0; --idx) {
      strides.output_stride[idx] = out_shape[idx + 1] * strides.output_stride[idx + 1];
      strides.input_stride[idx] = inp_shape[idx + 1] * strides.input_stride[idx + 1];
      output_num *= out_shape[idx];
    }
  }
  for (size_t idx = 0; idx < dim_size; ++idx) {
    strides.input_stride[idx] = (inp_shape[idx] == 1) ? 0 : strides.input_stride[idx];
  }
  size_t thread_num = output_num > 1024 ? 1024 : output_num;
  if (inp_shape.back() == 1) {
    BroadcastToVecCuda<T><<<CUDA_BLOCKS_CAL(device_id, output_num, thread_num), thread_num, 0, cuda_stream>>>(
      dim_size, output_num, strides, input, output, out_vec_size);
  } else {
    BroadcastToCpyCuda<T><<<CUDA_BLOCKS_CAL(device_id, output_num, thread_num), thread_num, 0, cuda_stream>>>(
      dim_size, output_num, strides, input, output, out_vec_size);
  }
  CHECK_CUDA_LAUNCH_SUCCESS();
}

template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<bool>(const std::vector<int64_t> &inp_shape,
                                                          const std::vector<int64_t> &out_shape, bool *input,
                                                          bool *output, size_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<int8_t>(const std::vector<int64_t> &inp_shape,
                                                            const std::vector<int64_t> &out_shape, int8_t *input,
                                                            int8_t *output, size_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<int16_t>(const std::vector<int64_t> &inp_shape,
                                                             const std::vector<int64_t> &out_shape, int16_t *input,
                                                             int16_t *output, size_t device_id,
                                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<int32_t>(const std::vector<int64_t> &inp_shape,
                                                             const std::vector<int64_t> &out_shape, int32_t *input,
                                                             int32_t *output, size_t device_id,
                                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<int64_t>(const std::vector<int64_t> &inp_shape,
                                                             const std::vector<int64_t> &out_shape, int64_t *input,
                                                             int64_t *output, size_t device_id,
                                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<uint8_t>(const std::vector<int64_t> &inp_shape,
                                                             const std::vector<int64_t> &out_shape, uint8_t *input,
                                                             uint8_t *output, size_t device_id,
                                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<uint16_t>(const std::vector<int64_t> &inp_shape,
                                                              const std::vector<int64_t> &out_shape, uint16_t *input,
                                                              uint16_t *output, size_t device_id,
                                                              cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<uint32_t>(const std::vector<int64_t> &inp_shape,
                                                              const std::vector<int64_t> &out_shape, uint32_t *input,
                                                              uint32_t *output, size_t device_id,
                                                              cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<uint64_t>(const std::vector<int64_t> &inp_shape,
                                                              const std::vector<int64_t> &out_shape, uint64_t *input,
                                                              uint64_t *output, size_t device_id,
                                                              cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<half>(const std::vector<int64_t> &inp_shape,
                                                          const std::vector<int64_t> &out_shape, half *input,
                                                          half *output, size_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<float>(const std::vector<int64_t> &inp_shape,
                                                           const std::vector<int64_t> &out_shape, float *input,
                                                           float *output, size_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<double>(const std::vector<int64_t> &inp_shape,
                                                            const std::vector<int64_t> &out_shape, double *input,
                                                            double *output, size_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<Complex<float>>(const std::vector<int64_t> &inp_shape,
                                                                    const std::vector<int64_t> &out_shape,
                                                                    Complex<float> *input, Complex<float> *output,
                                                                    size_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t BroadcastToOpt<Complex<double>>(const std::vector<int64_t> &inp_shape,
                                                                     const std::vector<int64_t> &out_shape,
                                                                     Complex<double> *input, Complex<double> *output,
                                                                     size_t device_id, cudaStream_t cuda_stream);
