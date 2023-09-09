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
 * WITH WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <math.h>
#include <vector>
#include <iostream>
#include "include/cuda_fp16.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/broadcast/broadcast_ops_common.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_vectorized_impl.cuh"

constexpr uint kDefaultThreads = 256;
constexpr uint kStrideLength = 8;
struct UnaryBroadcastStrideInfo {
  size_t input_stride[kStrideLength];
  size_t output_stride[kStrideLength];
};

struct BinaryBroadcastStrideInfo {
  size_t in0_stride[kStrideLength];
  size_t in1_stride[kStrideLength];
  size_t out_stride[kStrideLength];
};

struct TernaryBroadcastStrideInfo {
  size_t in0_stride[kStrideLength];
  size_t in1_stride[kStrideLength];
  size_t in2_stride[kStrideLength];
  size_t out_stride[kStrideLength];
};

template <typename T, size_t VecSize>
struct Vec {
  T data[VecSize];
};

enum class ScalarOption {
  NoScalar = 0,
  In0Scalar = 1,
  In1Scalar = 2,
};

int64_t SizeOf(const std::vector<int64_t> shape_vec) {
  size_t data_size = 1;
  for (auto dim : shape_vec) {
    data_size *= dim;
  }
  return data_size;
}

bool IsNeedBroadcast(const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape) {
  if (in0_shape.size() != in1_shape.size()) {
    return true;
  }
  for (size_t i = 0; i < in0_shape.size(); i++) {
    if (in0_shape[i] != in1_shape[i]) {
      return true;
    }
  }
  return false;
}

void CalSimplifyShape(const std::vector<int64_t> &aligned_in0_shape, const std::vector<int64_t> &aligned_in1_shape,
                      const std::vector<int64_t> &aligned_out_shape, std::vector<int64_t> *simplified_in0_shape,
                      std::vector<int64_t> *simplified_in1_shape, std::vector<int64_t> *simplified_out_shape) {
  // simplify shape
  simplified_in0_shape->clear();
  simplified_in1_shape->clear();
  simplified_out_shape->clear();

  auto CalStatus = [](int64_t in0_val, int64_t in1_val) -> int {
    if (in0_val == 1 || in1_val == 1) {
      if (in0_val == 1) {
        if (in1_val == 1) {
          return 0;
        } else {
          return 1;
        }
      } else {
        return 2;
      }
    } else {
      return 3;
    }
  };
  size_t head_idx = 0;
  int head_status = CalStatus(aligned_in0_shape[head_idx], aligned_in1_shape[head_idx]);
  while (head_status == 0 && head_idx < aligned_out_shape.size() - 1) {
    ++head_idx;
    head_status = CalStatus(aligned_in0_shape[head_idx], aligned_in1_shape[head_idx]);
  }
  if (head_idx == aligned_out_shape.size() - 1) {
    simplified_in0_shape->emplace_back(aligned_in0_shape.back());
    simplified_in1_shape->emplace_back(aligned_in1_shape.back());
    simplified_out_shape->emplace_back(aligned_out_shape.back());
    return;
  }
  while (head_idx < aligned_out_shape.size()) {
    int64_t in0_merged = aligned_in0_shape[head_idx];
    int64_t in1_merged = aligned_in1_shape[head_idx];
    int64_t out_merged = aligned_out_shape[head_idx];
    size_t tail_idx = head_idx + 1;
    while (tail_idx < aligned_out_shape.size()) {
      int tail_status = CalStatus(aligned_in0_shape[tail_idx], aligned_in1_shape[tail_idx]);
      if (tail_status * head_status == 0 || head_status == tail_status) {
        in0_merged *= aligned_in0_shape[tail_idx];
        in1_merged *= aligned_in1_shape[tail_idx];
        out_merged *= aligned_out_shape[tail_idx];
        ++tail_idx;
      } else {
        head_status = tail_status;
        break;
      }
    }
    head_idx = tail_idx;
    simplified_in0_shape->emplace_back(in0_merged);
    simplified_in1_shape->emplace_back(in1_merged);
    simplified_out_shape->emplace_back(out_merged);
  }
}

void SimplifyBinaryBroadcastShape(const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,
                                  const std::vector<int64_t> &out_shape, std::vector<int64_t> *simplified_in0_shape,
                                  std::vector<int64_t> *simplified_in1_shape,
                                  std::vector<int64_t> *simplified_out_shape) {
  size_t out_rank = out_shape.size();
  size_t l_rank = in0_shape.size();
  size_t r_rank = in1_shape.size();
  size_t l_offset = out_rank - l_rank;
  std::vector<int64_t> aligned_in0_shape(in0_shape);
  std::vector<int64_t> aligned_in1_shape(in1_shape);
  std::vector<int64_t> aligned_out_shape(out_shape);
  if (aligned_in0_shape.size() == 0) {
    aligned_in0_shape.emplace_back(1);
  }
  if (aligned_in1_shape.size() == 0) {
    aligned_in1_shape.emplace_back(1);
  }
  if (aligned_out_shape.size() == 0) {
    aligned_out_shape.emplace_back(1);
  }
  // broadcast shape
  if (l_offset > 0) {
    std::vector<int64_t> insert_lft(l_offset, 1);
    aligned_in0_shape.insert(aligned_in0_shape.begin(), insert_lft.begin(), insert_lft.end());
  }
  size_t r_offset = out_rank - r_rank;
  if (r_offset > 0) {
    std::vector<int64_t> insert_rht(r_offset, 1);
    aligned_in1_shape.insert(aligned_in1_shape.begin(), insert_rht.begin(), insert_rht.end());
  }
  CalSimplifyShape(aligned_in0_shape, aligned_in1_shape, aligned_out_shape, simplified_in0_shape, simplified_in1_shape,
                   simplified_out_shape);
}

void SimplifyBroadcastToShape(const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape,
                              std::vector<int64_t> *simplified_inp_shape, std::vector<int64_t> *simplified_out_shape) {
  std::vector<int64_t> aligned_inp_shape(inp_shape);
  std::vector<int64_t> aligned_out_shape(out_shape);
  if (aligned_inp_shape.size() == 0) {
    aligned_inp_shape.emplace_back(1);
  }
  if (aligned_out_shape.size() == 0) {
    aligned_out_shape.emplace_back(1);
  }
  size_t offset = aligned_out_shape.size() - aligned_inp_shape.size();
  // broadcast shape
  if (offset > 0) {
    std::vector<int64_t> insert_shape(offset, 1);
    aligned_inp_shape.insert(aligned_inp_shape.begin(), insert_shape.begin(), insert_shape.end());
  }

  // simplify shape
  simplified_inp_shape->clear();
  simplified_out_shape->clear();

  auto CalStatus = [](int64_t inp_val, int64_t out_val) -> int {
    if (inp_val == 1) {
      if (out_val == 1) {
        return 0;
      } else {
        return 1;
      }
    } else {
      return 2;
    }
  };
  size_t head_idx = 0;
  int head_status = CalStatus(aligned_inp_shape[head_idx], aligned_out_shape[head_idx]);
  while (head_status == 0 && head_idx < aligned_out_shape.size() - 1) {
    ++head_idx;
    head_status = CalStatus(aligned_inp_shape[head_idx], aligned_out_shape[head_idx]);
  }
  if (head_idx == aligned_out_shape.size() - 1) {
    simplified_inp_shape->emplace_back(aligned_inp_shape.back());
    simplified_out_shape->emplace_back(aligned_out_shape.back());
    return;
  }
  while (head_idx < aligned_out_shape.size()) {
    int64_t inp_merged = aligned_inp_shape[head_idx];
    int64_t out_merged = aligned_out_shape[head_idx];
    size_t tail_idx = head_idx + 1;
    while (tail_idx < aligned_out_shape.size()) {
      int tail_status = CalStatus(aligned_inp_shape[tail_idx], aligned_out_shape[tail_idx]);
      if (tail_status * head_status == 0 || head_status == tail_status) {
        inp_merged *= aligned_inp_shape[tail_idx];
        out_merged *= aligned_out_shape[tail_idx];
        ++tail_idx;
      } else {
        head_status = tail_status;
        break;
      }
    }
    head_idx = tail_idx;
    simplified_inp_shape->emplace_back(inp_merged);
    simplified_out_shape->emplace_back(out_merged);
  }
}


UnaryBroadcastStrideInfo UnaryBroadcastCalStride(const size_t dim_size, const std::vector<int64_t> &inp_shape,
                                                 const std::vector<int64_t> &out_shape) {
  UnaryBroadcastStrideInfo strides;
  strides.input_stride[dim_size - 1] = 1;
  strides.output_stride[dim_size - 1] = 1;
  for (int64_t idx = dim_size - 2; idx >= 0; --idx) {
    strides.output_stride[idx] = out_shape[idx + 1] * strides.output_stride[idx + 1];
    strides.input_stride[idx] = inp_shape[idx + 1] * strides.input_stride[idx + 1];
  }
  for (size_t idx = 0; idx < dim_size; ++idx) {
    strides.input_stride[idx] = (inp_shape[idx] == 1) ? 0 : strides.input_stride[idx];
  }
  return strides;
}

BinaryBroadcastStrideInfo BinaryBroadcastCalStride(const size_t dim_size, const std::vector<int64_t> &in0_shape,
                                                   const std::vector<int64_t> &in1_shape,
                                                   const std::vector<int64_t> &out_shape) {
  BinaryBroadcastStrideInfo strides;
  strides.in0_stride[dim_size - 1] = 1;
  strides.in1_stride[dim_size - 1] = 1;
  strides.out_stride[dim_size - 1] = 1;
  for (int64_t idx = dim_size - 2; idx >= 0; --idx) {
    strides.out_stride[idx] = out_shape[idx + 1] * strides.out_stride[idx + 1];
    strides.in0_stride[idx] = in0_shape[idx + 1] * strides.in0_stride[idx + 1];
    strides.in1_stride[idx] = in1_shape[idx + 1] * strides.in1_stride[idx + 1];
  }
  for (size_t idx = 0; idx < dim_size; ++idx) {
    strides.in0_stride[idx] = (in0_shape[idx] == 1) ? 0 : strides.in0_stride[idx];
    strides.in1_stride[idx] = (in1_shape[idx] == 1) ? 0 : strides.in1_stride[idx];
  }
  return strides;
}

TernaryBroadcastStrideInfo TernaryBroadcastCalStride(const size_t dim_size, const std::vector<int64_t> &in0_shape,
                                                     const std::vector<int64_t> &in1_shape,
                                                     const std::vector<int64_t> &in2_shape,
                                                     const std::vector<int64_t> &out_shape) {
  TernaryBroadcastStrideInfo strides;
  strides.in0_stride[dim_size - 1] = 1;
  strides.in1_stride[dim_size - 1] = 1;
  strides.in2_stride[dim_size - 1] = 1;
  strides.out_stride[dim_size - 1] = 1;
  for (int64_t idx = dim_size - 2; idx >= 0; --idx) {
    strides.out_stride[idx] = out_shape[idx + 1] * strides.out_stride[idx + 1];
    strides.in0_stride[idx] = in0_shape[idx + 1] * strides.in0_stride[idx + 1];
    strides.in1_stride[idx] = in1_shape[idx + 1] * strides.in1_stride[idx + 1];
    strides.in2_stride[idx] = in2_shape[idx + 1] * strides.in2_stride[idx + 1];
  }
  for (size_t idx = 0; idx < dim_size; ++idx) {
    strides.in0_stride[idx] = (in0_shape[idx] == 1) ? 0 : strides.in0_stride[idx];
    strides.in1_stride[idx] = (in1_shape[idx] == 1) ? 0 : strides.in1_stride[idx];
    strides.in2_stride[idx] = (in2_shape[idx] == 1) ? 0 : strides.in2_stride[idx];
  }
  return strides;
}


static __device__ size_t UnaryCalInPosByOutPos(size_t out_pos, size_t dim_size,
                                               const UnaryBroadcastStrideInfo &strides) {
  size_t in_pos = 0;
  size_t tmp_idx = 0;
  for (int idx = 0; idx < dim_size; ++idx) {
    tmp_idx = out_pos / strides.output_stride[idx];
    in_pos += tmp_idx * strides.input_stride[idx];
    out_pos -= tmp_idx * strides.output_stride[idx];
  }
  return in_pos;
}

static __device__ Vec<size_t, 2> BinaryCalInPosByOutPos(size_t out_pos, size_t dim_size,
                                                        const BinaryBroadcastStrideInfo &strides) {
  Vec<size_t, 2> in_pos = {0, 0};
  size_t tmp_idx = 0;
  for (int idx = 0; idx < dim_size; ++idx) {
    tmp_idx = out_pos / strides.out_stride[idx];
    in_pos.data[0] += tmp_idx * strides.in0_stride[idx];
    in_pos.data[1] += tmp_idx * strides.in1_stride[idx];
    out_pos -= tmp_idx * strides.out_stride[idx];
  }
  return in_pos;
}

static __device__ Vec<size_t, 3> TernaryCalInPosByOutPos(size_t out_pos, size_t dim_size,
                                                         const TernaryBroadcastStrideInfo &strides) {
  Vec<size_t, 3> in_pos = {0, 0, 0};
  size_t tmp_idx = 0;
  for (int idx = 0; idx < dim_size; ++idx) {
    tmp_idx = out_pos / strides.out_stride[idx];
    in_pos.data[0] += tmp_idx * strides.in0_stride[idx];
    in_pos.data[1] += tmp_idx * strides.in1_stride[idx];
    in_pos.data[2] += tmp_idx * strides.in2_stride[idx];
    out_pos -= tmp_idx * strides.out_stride[idx];
  }
  return in_pos;
}

template <BroadcastOpType OP, typename Inp_t, typename Out_t>
__global__ void UnaryWithBroadcastKernel(UnaryFunc<OP, Inp_t, Out_t> func, size_t dim_size, size_t out_num,
                                         UnaryBroadcastStrideInfo strides, Inp_t *in, Out_t *out) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_num; pos += blockDim.x * gridDim.x) {
    size_t in_pos = UnaryCalInPosByOutPos(pos, dim_size, strides);
    out[pos] = func(in[in_pos]);
  }
}

template <BroadcastOpType OP, typename In0_t, typename In1_t, typename Out_t>
__global__ void BinaryWithBroadcastKernel(BinaryFunc<OP, In0_t, In1_t, Out_t> func, size_t dim_size, size_t out_num,
                                          BinaryBroadcastStrideInfo strides, In0_t *in0, In1_t *in1, Out_t *out) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_num; pos += blockDim.x * gridDim.x) {
    Vec<size_t, 2> in_pos = BinaryCalInPosByOutPos(pos, dim_size, strides);
    out[pos] = func(in0[in_pos.data[0]], in1[in_pos.data[1]]);
  }
}

template <BroadcastOpType OP, typename In0_t, typename In1_t, typename Out_t>
__global__ void BinaryWithoutBroadcastIn0Scalar(BinaryFunc<OP, In0_t, In1_t, Out_t> func, size_t out_num, In0_t *in0,
                                                In1_t *in1, Out_t *out) {
  In0_t in0_scalar = in0[0];
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_num; pos += blockDim.x * gridDim.x) {
    out[pos] = func(in0_scalar, in1[pos]);
  }
}

template <BroadcastOpType OP, typename In0_t, typename In1_t, typename Out_t>
__global__ void BinaryWithoutBroadcastIn1Scalar(BinaryFunc<OP, In0_t, In1_t, Out_t> func, size_t out_num, In0_t *in0,
                                                In1_t *in1, Out_t *out) {
  In1_t in1_scalar = in1[0];
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_num; pos += blockDim.x * gridDim.x) {
    out[pos] = func(in0[pos], in1_scalar);
  }
}

template <BroadcastOpType OP, typename In0_t, typename In1_t, typename Out_t>
__global__ void BinaryWithoutBroadcastNoScalar(BinaryFunc<OP, In0_t, In1_t, Out_t> func, size_t out_num, In0_t *in0,
                                               In1_t *in1, Out_t *out) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_num; pos += blockDim.x * gridDim.x) {
    out[pos] = func(in0[pos], in1[pos]);
  }
}

template <BroadcastOpType OP, typename In0_t, typename In1_t, typename Out_t>
cudaError_t BinaryWithBroadcast(BinaryFunc<OP, In0_t, In1_t, Out_t> func, size_t out_num,
                                const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,
                                const std::vector<int64_t> &out_shape, In0_t *in0, In1_t *in1, Out_t *out,
                                cudaStream_t cuda_stream) {
  const size_t dim_size = out_shape.size();
  BinaryBroadcastStrideInfo strides = BinaryBroadcastCalStride(dim_size, in0_shape, in1_shape, out_shape);
  size_t thread_num = out_num > kDefaultThreads ? kDefaultThreads : out_num;
  BinaryWithBroadcastKernel<OP, In0_t, In1_t, Out_t>
    <<<CUDA_BLOCKS_CAL(GET_CTX_DEVICE_ID, out_num, thread_num), thread_num, 0, cuda_stream>>>(func, dim_size, out_num,
                                                                                              strides, in0, in1, out);
  return GetCudaStatus();
}

template <BroadcastOpType OP, typename In0_t, typename In1_t, typename Out_t>
cudaError_t BinaryWithoutBroadcast(BinaryFunc<OP, In0_t, In1_t, Out_t> func, ScalarOption scalar_option, size_t out_num,
                                   Out_t *out, In0_t *in0, In1_t *in1, cudaStream_t cuda_stream) {
  size_t thread_num = out_num > kDefaultThreads ? kDefaultThreads : out_num;
  if (scalar_option == ScalarOption::In0Scalar) {
    BinaryWithoutBroadcastIn0Scalar<OP, In0_t, In1_t, Out_t>
      <<<CUDA_BLOCKS_CAL(GET_CTX_DEVICE_ID, out_num, thread_num), thread_num, 0, cuda_stream>>>(func, out_num, in0, in1,
                                                                                                out);
  } else if (scalar_option == ScalarOption::In1Scalar) {
    BinaryWithoutBroadcastIn1Scalar<OP, In0_t, In1_t, Out_t>
      <<<CUDA_BLOCKS_CAL(GET_CTX_DEVICE_ID, out_num, thread_num), thread_num, 0, cuda_stream>>>(func, out_num, in0, in1,
                                                                                                out);
  } else {
    if (out_num < 32 * kDefaultThreads) {
      BinaryWithoutBroadcastNoScalar<OP, In0_t, In1_t, Out_t>
        <<<CUDA_BLOCKS_CAL(GET_CTX_DEVICE_ID, out_num, thread_num), thread_num, 0, cuda_stream>>>(func, out_num, in0,
                                                                                                  in1, out);
    } else {
      cuda::elementwise::BinaryInUnaryOut(func, out_num, out, in0, in1, cuda_stream);
    }
  }
  return GetCudaStatus();
}

template <BroadcastOpType OP, typename In0_t, typename In1_t, typename In2_t, typename Out_t>
__global__ void TernaryWithBroadcastKernel(TernaryFunc<OP, In0_t, In1_t, In2_t, Out_t> func, size_t dim_size,
                                           size_t out_num, TernaryBroadcastStrideInfo strides, In0_t *in0, In1_t *in1,
                                           In2_t *in2, Out_t *out) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_num; pos += blockDim.x * gridDim.x) {
    Vec<size_t, 3> in_pos = TernaryCalInPosByOutPos(pos, dim_size, strides);
    out[pos] = func(in0[in_pos.data[0]], in1[in_pos.data[1]], in2[in_pos.data[2]], pos);
  }
}

template <enum BroadcastOpType OP, typename Inp_t, typename Out_t>
cudaError_t UnaryOpWithBroadcastCudaFunc(const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape,
                                         Inp_t *input, Out_t *output, cudaStream_t cuda_stream) {
  UnaryFunc<OP, Inp_t, Out_t> func;
  const size_t dim_size = out_shape.size();
  size_t out_num = SizeOf(out_shape);
  std::vector<int64_t> simplified_inp_shape;
  std::vector<int64_t> simplified_out_shape;

  SimplifyBroadcastToShape(inp_shape, out_shape, &simplified_inp_shape, &simplified_out_shape);

  if (out_num > 1 && IsNeedBroadcast(simplified_inp_shape, simplified_out_shape)) {
     UnaryBroadcastStrideInfo strides = UnaryBroadcastCalStride(dim_size, simplified_inp_shape, simplified_out_shape);
      size_t thread_num = out_num > kDefaultThreads ? kDefaultThreads : out_num;
      UnaryWithBroadcastKernel<OP, Inp_t, Out_t>
        <<<CUDA_BLOCKS_CAL(GET_CTX_DEVICE_ID, out_num, thread_num), thread_num, 0, cuda_stream>>>(func, dim_size, out_num,
                                                                                                  strides, input, output);
  } else {
      cuda::elementwise::UnaryInUnaryOut(func, out_num, output, input, cuda_stream);
  }
  return GetCudaStatus();
}

template <enum BroadcastOpType OP, typename In0_t, typename In1_t, typename Out_t>
cudaError_t BinaryOpWithBroadcastCudaFunc(const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,
                                          const std::vector<int64_t> &out_shape, In0_t *in0, In1_t *in1, Out_t *out,
                                          cudaStream_t cuda_stream) {
  BinaryFunc<OP, In0_t, In1_t, Out_t> func;
  std::vector<int64_t> simplified_in0_shape;
  std::vector<int64_t> simplified_in1_shape;
  std::vector<int64_t> simplified_out_shape;
  SimplifyBinaryBroadcastShape(in0_shape, in1_shape, out_shape, &simplified_in0_shape, &simplified_in1_shape,
                               &simplified_out_shape);
  auto input0_num = SizeOf(simplified_in0_shape);
  auto input1_num = SizeOf(simplified_in1_shape);
  auto out_num = SizeOf(simplified_out_shape);
  if (input0_num > 1 && input1_num > 1 && IsNeedBroadcast(simplified_in0_shape, simplified_in1_shape)) {
    return BinaryWithBroadcast<OP, In0_t, In1_t, Out_t>(func, out_num, simplified_in0_shape, simplified_in1_shape,
                                                        simplified_out_shape, in0, in1, out, cuda_stream);
  } else {
    ScalarOption scalar_option = ScalarOption::NoScalar;
    if (simplified_in0_shape.size() == 1 && simplified_in0_shape[0] == 1) {
      scalar_option = ScalarOption::In0Scalar;
    }
    if (simplified_in1_shape.size() == 1 && simplified_in1_shape[0] == 1) {
      scalar_option = ScalarOption::In1Scalar;
    }
    return BinaryWithoutBroadcast<OP, In0_t, In1_t, Out_t>(func, scalar_option, out_num, out, in0, in1, cuda_stream);
  }
}

template <enum BroadcastOpType OP, typename In0_t, typename In1_t, typename In2_t, typename Out_t>
cudaError_t TernaryOpWithBroadcastCudaFunc(const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,
                                           const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape,
                                           In0_t *in0, In1_t *in1, In2_t *in2, Out_t *output,
                                           const std::vector<int64_t> &scalars, cudaStream_t cuda_stream) {
  TernaryFunc<OP, In0_t, In1_t, In2_t, Out_t> func{scalars};
  const size_t dim_size = out_shape.size();
  size_t out_num = SizeOf(out_shape);
  TernaryBroadcastStrideInfo strides = TernaryBroadcastCalStride(dim_size, in0_shape, in1_shape, in2_shape, out_shape);
  size_t thread_num = out_num > kDefaultThreads ? kDefaultThreads : out_num;
  TernaryWithBroadcastKernel<OP, In0_t, In1_t, In2_t, Out_t>
    <<<CUDA_BLOCKS_CAL(GET_CTX_DEVICE_ID, out_num, thread_num), thread_num, 0, cuda_stream>>>(
      func, dim_size, out_num, strides, in0, in1, in2, output);
  return GetCudaStatus();
}