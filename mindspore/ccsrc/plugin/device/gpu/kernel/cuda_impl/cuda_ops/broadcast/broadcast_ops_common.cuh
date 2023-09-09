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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BROADCAST_OPS_COMMON_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BROADCAST_OPS_COMMON_CUH_

#include <limits.h>
#include <cmath>
#include <type_traits>
#include "include/cuda_fp16.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/broadcast/broadcast_types.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/broadcast/broadcast_pub_func.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_func.cuh"

int64_t SizeOf(const std::vector<int64_t> shape_vec) {
  size_t data_size = 1;
  for (auto dim : shape_vec) {
    data_size *= dim;
  }
  return data_size;
}

bool IsBinaryBroadcast(const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape) {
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

template <enum BroadcastOpType op, typename Inp_t, typename Out_t, typename Enabled = std::true_type>
struct UnaryFunc {
  __device__ __host__ __forceinline__ UnaryFunc() {}
  __device__ __forceinline__ Out_t operator()(Inp_t val) const { return Out_t(0.0); }
};

template <enum BroadcastOpType op, typename In0_t, typename In1_t, typename Out_t, typename Enabled = std::true_type>
struct BinaryFunc {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Out_t operator()(In0_t val0, In1_t val1) const { return Out_t(0.0); }
};

template <enum BroadcastOpType op, typename In0_t, typename In1_t, typename In2_t, typename Out_t,
          typename Enabled = std::true_type>
struct TernaryFunc {
  __device__ __host__ __forceinline__ TernaryFunc() {}
  __device__ __host__ __forceinline__ TernaryFunc(const std::vector<int64_t> &scalars) {}
  __device__ __forceinline__ Out_t operator()(In0_t val0, In1_t val1, In2_t val2, size_t pos) const {
    return Out_t(0.0);
  }
};

#define REGISTER_BROADCAST_UNARY_OP_CUDA_FUNC_BOOL_TYPE(op)                                             \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, bool, bool>(                    \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, bool *inp, bool *out, \
    cudaStream_t cuda_stream);

#define REGISTER_BROADCAST_UNARY_OP_CUDA_FUNC_INT_TYPE(op)                                                      \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, int8_t, int8_t>(                        \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, int8_t *inp, int8_t *out,     \
    cudaStream_t cuda_stream);                                                                                  \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, uint8_t, uint8_t>(                      \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, uint8_t *inp, uint8_t *out,   \
    cudaStream_t cuda_stream);                                                                                  \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, int16_t, int16_t>(                      \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, int16_t *inp, int16_t *out,   \
    cudaStream_t cuda_stream);                                                                                  \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, uint16_t, uint16_t>(                    \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, uint16_t *inp, uint16_t *out, \
    cudaStream_t cuda_stream);                                                                                  \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, int32_t, int32_t>(                      \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, int32_t *inp, int32_t *out,   \
    cudaStream_t cuda_stream);                                                                                  \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, uint32_t, uint32_t>(                    \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, uint32_t *inp, uint32_t *out, \
    cudaStream_t cuda_stream);                                                                                  \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, int64_t, int64_t>(                      \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, int64_t *inp, int64_t *out,   \
    cudaStream_t cuda_stream);                                                                                  \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, uint64_t, uint64_t>(                    \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, uint64_t *inp, uint64_t *out, \
    cudaStream_t cuda_stream)

#define REGISTER_BROADCAST_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(op)                                                \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, double, double>(                    \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, double *inp, double *out, \
    cudaStream_t cuda_stream);                                                                              \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, float, float>(                      \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, float *inp, float *out,   \
    cudaStream_t cuda_stream);                                                                              \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, half, half>(                        \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, half *inp, half *out,     \
    cudaStream_t cuda_stream);

#define REGISTER_BROADCAST_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(op)                                    \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, float, Complex<float>>(   \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, float *input,   \
    Complex<float> *output, cudaStream_t cuda_stream);                                            \
  template CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc<op, double, Complex<double>>( \
    const std::vector<int64_t> &inp_shape, const std::vector<int64_t> &out_shape, double *input,  \
    Complex<double> *output, cudaStream_t cuda_stream)

#define REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_BOOL_TYPE(op)                                \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, bool, bool, bool>( \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,           \
    const std::vector<int64_t> &out_shape, bool *in0, bool *in1, bool *out, cudaStream_t cuda_stream);

#define REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_INT_TYPE(op)                                                        \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int8_t, int8_t, int8_t>(                  \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &out_shape, int8_t *in0, int8_t *in1, int8_t *out, cudaStream_t cuda_stream);       \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint8_t, uint8_t, uint8_t>(               \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &out_shape, uint8_t *in0, uint8_t *in1, uint8_t *out, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int16_t, int16_t, int16_t>(               \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &out_shape, int16_t *in0, int16_t *in1, int16_t *out, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint16_t, uint16_t, uint16_t>(            \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &out_shape, uint16_t *in0, uint16_t *in1, uint16_t *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int32_t, int32_t, int32_t>(               \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &out_shape, int32_t *in0, int32_t *in1, int32_t *out, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint32_t, uint32_t, uint32_t>(            \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &out_shape, uint32_t *in0, uint32_t *in1, uint32_t *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int64_t, int64_t, int64_t>(               \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &out_shape, int64_t *in0, int64_t *in1, int64_t *out, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint64_t, uint64_t, uint64_t>(            \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &out_shape, uint64_t *in0, uint64_t *in1, uint64_t *out, cudaStream_t cuda_stream)

#define REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(op)                                                \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, double, double, double>(            \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                            \
    const std::vector<int64_t> &out_shape, double *in0, double *in1, double *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, float, float, float>(               \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                            \
    const std::vector<int64_t> &out_shape, float *in0, float *in1, float *out, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, half, half, half>(                  \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                            \
    const std::vector<int64_t> &out_shape, half *in0, half *in1, half *out, cudaStream_t cuda_stream);

#define REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(op)                                                     \
  template CUDA_LIB_EXPORT cudaError_t                                                                              \
  BinaryOpWithBroadcastCudaFunc<op, Complex<float>, Complex<float>, Complex<float>>(                                \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                   \
    const std::vector<int64_t> &out_shape, Complex<float> *in0, Complex<float> *in1, Complex<float> *out,           \
    cudaStream_t cuda_stream);                                                                                      \
  template CUDA_LIB_EXPORT cudaError_t                                                                              \
  BinaryOpWithBroadcastCudaFunc<op, Complex<double>, Complex<double>, Complex<double>>(                             \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                   \
    const std::vector<int64_t> &out_shape, Complex<double> *in0, Complex<double> *in1, Complex<double> *out,        \
    cudaStream_t cuda_stream);                                                                                      \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, Complex<float>, float, Complex<float>>(    \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                   \
    const std::vector<int64_t> &out_shape, Complex<float> *in0, float *in1, Complex<float> *out,                    \
    cudaStream_t cuda_stream);                                                                                      \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, float, Complex<float>, Complex<float>>(    \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                   \
    const std::vector<int64_t> &out_shape, float *in0, Complex<float> *in1, Complex<float> *out,                    \
    cudaStream_t cuda_stream);                                                                                      \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, double, Complex<double>, Complex<double>>( \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                   \
    const std::vector<int64_t> &out_shape, double *in0, Complex<double> *in1, Complex<double> *out,                 \
    cudaStream_t cuda_stream);                                                                                      \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, Complex<double>, double, Complex<double>>( \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                   \
    const std::vector<int64_t> &out_shape, Complex<double> *in0, double *in1, Complex<double> *out,                 \
    cudaStream_t cuda_stream)

#define REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_COMPARE_TYPE(op)                                                       \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, double, double, bool>(                       \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, double *input0, double *input1, bool *output, cudaStream_t cuda_stream);   \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, float, float, bool>(                         \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, float *input0, float *input1, bool *output, cudaStream_t cuda_stream);     \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, half, half, bool>(                           \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, half *input0, half *input1, bool *output, cudaStream_t cuda_stream);       \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, bool, bool, bool>(                           \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, bool *input0, bool *input1, bool *output, cudaStream_t cuda_stream);       \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int8_t, int8_t, bool>(                       \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, int8_t *input0, int8_t *input1, bool *output, cudaStream_t cuda_stream);   \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint8_t, uint8_t, bool>(                     \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, uint8_t *input0, uint8_t *input1, bool *output, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int16_t, int16_t, bool>(                     \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, int16_t *input0, int16_t *input1, bool *output, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint16_t, uint16_t, bool>(                   \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, uint16_t *input0, uint16_t *input1, bool *output,                          \
    cudaStream_t cuda_stream);                                                                                        \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int32_t, int32_t, bool>(                     \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, int32_t *input0, int32_t *input1, bool *output, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint32_t, uint32_t, bool>(                   \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, uint32_t *input0, uint32_t *input1, bool *output,                          \
    cudaStream_t cuda_stream);                                                                                        \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, int64_t, int64_t, bool>(                     \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, int64_t *input0, int64_t *input1, bool *output, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, uint64_t, uint64_t, bool>(                   \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &out_shape, uint64_t *input0, uint64_t *input1, bool *output, cudaStream_t cuda_stream)

// now only for complex op
#define REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_COMPLEX(op)                                                 \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, float, float, Complex<float>>(    \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                          \
    const std::vector<int64_t> &out_shape, float *input0, float *input1, Complex<float> *output,           \
    cudaStream_t cuda_stream);                                                                             \
  template CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc<op, double, double, Complex<double>>( \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                          \
    const std::vector<int64_t> &out_shape, double *input0, double *input1, Complex<double> *output,        \
    cudaStream_t cuda_stream)

#define REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_BOOL_TYPE(op)                                                      \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, bool, bool, bool, bool>(                 \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &in1_shape, const std::vector<int64_t> &out_shape, bool *in0, bool *in1, bool *in2, \
    bool *out, cudaStream_t cuda_stream);

#define REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_INT_TYPE(op)                                                       \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, int8_t, int8_t, int8_t, int8_t>(         \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, int8_t *in0, int8_t *in1,        \
    int8_t *in2, int8_t *out, cudaStream_t cuda_stream);                                                           \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, uint8_t, uint8_t, uint8_t, uint8_t>(     \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, uint8_t *in0, uint8_t *in1,      \
    uint8_t *in2, uint8_t *out, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, int16_t, int16_t, int16_t, int16_t>(     \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, int16_t *in0, int16_t *in1,      \
    int16_t *in2, int16_t *out, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, uint16_t, uint16_t, uint16_t, uint16_t>( \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, uint16_t *in0, uint16_t *in1,    \
    uint16_t *in2, uint16_t *out, cudaStream_t cuda_stream);                                                       \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, int32_t, int32_t, int32_t, int32_t>(     \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, int32_t *in0, int32_t *in1,      \
    int32_t *in2, int32_t *out, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, uint32_t, uint32_t, uint32_t, uint32_t>( \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, uint32_t *in0, uint32_t *in1,    \
    uint32_t *in2, uint32_t *out, cudaStream_t cuda_stream);                                                       \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, int64_t, int64_t, int64_t, int64_t>(     \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, int64_t *in0, int64_t *in1,      \
    int64_t *in2, int64_t *out, cudaStream_t cuda_stream);                                                         \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, uint64_t, uint64_t, uint64_t, uint64_t>( \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                  \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, uint64_t *in0, uint64_t *in1,    \
    uint64_t *in2, uint64_t *out, cudaStream_t cuda_stream)

#define REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_FLOAT_TYPE(op)                                                        \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, double, double, double, double>(            \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, double *in0, double *in1,           \
    double *in2, double *out, cudaStream_t cuda_stream);                                                              \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, float, float, float, float>(                \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, float *in0, float *in1, float *in2, \
    float *out, cudaStream_t cuda_stream);                                                                            \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, half, half, half, half>(                    \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, half *in0, half *in1, half *in2,    \
    half *out, cudaStream_t cuda_stream);

#define REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(op, In0_t, In1_t, In2_t, Out_t)                                  \
  template CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc<op, In0_t, In1_t, In2_t, Out_t>(                \
    const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape,                                     \
    const std::vector<int64_t> &in2_shape, const std::vector<int64_t> &out_shape, In0_t *in0, In1_t *in1, In2_t *in2, \
    Out_t *out, const std::vector<int64_t> &scalars, cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BROADCAST_OPS_COMMON_CUH_
