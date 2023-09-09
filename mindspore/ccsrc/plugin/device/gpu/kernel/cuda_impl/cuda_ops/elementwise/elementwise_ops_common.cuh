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
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_pub_func.cuh"

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ELEMENTWISE_OPS_COMMON_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ELEMENTWISE_OPS_COMMON_CUH_

#define DEVICE __device__ __forceinline__
#define DEVICE_HOST __device__ __host__ __forceinline__

template <enum ElementwiseOpType Op, typename Inp_t, typename Out_t>
struct UnaryFunc {
  __device__ __host__ __forceinline__ UnaryFunc() {}
  __device__ __forceinline__ Out_t operator()(Inp_t val) const { return Out_t(0.0); }
};

template <enum ElementwiseOpType Op, typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Out_t operator()(In0_t val0, In1_t val1) const { return Out_t(0.0); }
};

template <enum ElementwiseOpType Op, typename In0_t, typename In1_t, typename In2_t, typename Out_t>
struct TernaryFunc {
  __device__ __host__ __forceinline__ TernaryFunc() {}
  __device__ __forceinline__ Out_t operator()(In0_t val0, In1_t val1, In2_t val2) const { return Out_t(0.0); }
};

// register for elementwise unary type
#define REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(Op)                          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, half, half>(     \
    const size_t num, const half *inp, half *out, cudaStream_t cuda_stream);            \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, float, float>(   \
    const size_t num, const float *inp, float *out, cudaStream_t cuda_stream);          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, double, double>( \
    const size_t num, const double *inp, double *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(Op)                       \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, bool, bool>( \
    const size_t num, const bool *inp, bool *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(Op)                              \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, int8_t, int8_t>(   \
    const size_t num, const int8_t *inp, int8_t *out, cudaStream_t cuda_stream);          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, int16_t, int16_t>( \
    const size_t num, const int16_t *inp, int16_t *out, cudaStream_t cuda_stream);        \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, int32_t, int32_t>( \
    const size_t num, const int32_t *inp, int32_t *out, cudaStream_t cuda_stream);        \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, int64_t, int64_t>( \
    const size_t num, const int64_t *inp, int64_t *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(Op)                               \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, uint8_t, uint8_t>(   \
    const size_t num, const uint8_t *inp, uint8_t *out, cudaStream_t cuda_stream);          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, uint16_t, uint16_t>( \
    const size_t num, const uint16_t *inp, uint16_t *out, cudaStream_t cuda_stream);        \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, uint32_t, uint32_t>( \
    const size_t num, const uint32_t *inp, uint32_t *out, cudaStream_t cuda_stream);        \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, uint64_t, uint64_t>( \
    const size_t num, const uint64_t *inp, uint64_t *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(Op)                                          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, Complex<float>, Complex<float>>(   \
    const size_t num, const Complex<float> *inp, Complex<float> *out, cudaStream_t cuda_stream);          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, Complex<double>, Complex<double>>( \
    const size_t num, const Complex<double> *inp, Complex<double> *out, cudaStream_t cuda_stream)

// register for elementwise binary type
#define REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(Op)                                  \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, half, half, half>(       \
    const size_t num, const half *in0, const half *in1, half *out, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, float, float, float>(    \
    const size_t num, const float *in0, const float *in1, float *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, double, double, double>( \
    const size_t num, const double *in0, const double *in1, double *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_BOOL_TYPE(Op)                             \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, bool, bool, bool>( \
    const size_t num, const bool *in0, const bool *in1, bool *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_INT_TYPE(Op)                                          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, int8_t, int8_t, int8_t>(       \
    const size_t num, const int8_t *in0, const int8_t *in1, int8_t *out, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, int16_t, int16_t, int16_t>(    \
    const size_t num, const int16_t *in0, const int16_t *in1, int16_t *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, int32_t, int32_t, int32_t>(    \
    const size_t num, const int32_t *in0, const int32_t *in1, int32_t *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, int64_t, int64_t, int64_t>(    \
    const size_t num, const int64_t *in0, const int64_t *in1, int64_t *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_UINT_TYPE(Op)                                            \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, uint8_t, uint8_t, uint8_t>(       \
    const size_t num, const uint8_t *in0, const uint8_t *in1, uint8_t *out, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, uint16_t, uint16_t, uint16_t>(    \
    const size_t num, const uint16_t *in0, const uint16_t *in1, uint16_t *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, uint32_t, uint32_t, uint32_t>(    \
    const size_t num, const uint32_t *in0, const uint32_t *in1, uint32_t *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<Op, uint64_t, uint64_t, uint64_t>(    \
    const size_t num, const uint64_t *in0, const uint64_t *in1, uint64_t *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(Op)                                   \
  template CUDA_LIB_EXPORT cudaError_t                                                              \
  ElementwiseOpsBinaryCudaFunc<Op, Complex<float>, Complex<float>, Complex<float>>(                 \
    const size_t num, const Complex<float> *in0, const Complex<float> *in1, Complex<float> *out,    \
    cudaStream_t cuda_stream);                                                                      \
  template CUDA_LIB_EXPORT cudaError_t                                                              \
  ElementwiseOpsBinaryCudaFunc<Op, Complex<double>, Complex<double>, Complex<double>>(              \
    const size_t num, const Complex<double> *in0, const Complex<double> *in1, Complex<double> *out, \
    cudaStream_t cuda_stream)

// register for elementwise ternary type
#define REGISTER_ELEMENTWISE_TERNARY_OP_CUDA_FUNC_FLOAT_TYPE(Op)                                                   \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, half, half, half, half>(                  \
    const size_t num, const half *in0, const half *in1, const half *in2, half *out, cudaStream_t cuda_stream);     \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, float, float, float>(                     \
    const size_t num, const float *in0, const float *in1, const float *in2, float *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, double, double, double>(                  \
    const size_t num, const double *in0, const double *in1, const double *in2, double *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_TERNARY_OP_CUDA_FUNC_BOOL_TYPE(Op)                             \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, bool, bool, bool>( \
    const size_t num, const bool *in0, const bool *in1, const bool *in2, bool *out, cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_TERNARY_OP_CUDA_FUNC_INT_TYPE(Op)                                                         \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, int8_t, int8_t, int8_t>(                      \
    const size_t num, const int8_t *in0, const int8_t *in1, const int8_t *in2, int8_t *out, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, int16_t, int16_t, int16_t>(                   \
    const size_t num, const int16_t *in0, const int16_t *in1, const int16_t *in2, int16_t *out,                        \
    cudaStream_t cuda_stream);                                                                                         \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, int32_t, int32_t, int32_t>(                   \
    const size_t num, const int32_t *in0, const int32_t *in1, const int32_t *in2, int32_t *out,                        \
    cudaStream_t cuda_stream);                                                                                         \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, int64_t, int64_t, int64_t>(                   \
    const size_t num, const int64_t *in0, const int64_t *in1, const int64_t *in2, int64_t *out,                        \
    cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_TERNARY_OP_CUDA_FUNC_UINT_TYPE(Op)                                         \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, uint8_t, uint8_t, uint8_t>(    \
    const size_t num, const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, uint8_t *out,         \
    cudaStream_t cuda_stream);                                                                          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, uint16_t, uint16_t, uint16_t>( \
    const size_t num, const uint16_t *in0, const uint16_t *in1, const uint16_t *in2, uint16_t *out,     \
    cudaStream_t cuda_stream);                                                                          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, uint32_t, uint32_t, uint32_t>( \
    const size_t num, const uint32_t *in0, const uint32_t *in1, const uint32_t *in2, uint32_t *out,     \
    cudaStream_t cuda_stream);                                                                          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsTernaryCudaFunc<Op, uint64_t, uint64_t, uint64_t>( \
    const size_t num, const uint64_t *in0, const uint64_t *in1, const uint64_t *in2, uint64_t *out,     \
    cudaStream_t cuda_stream)

#define REGISTER_ELEMENTWISE_TERNARY_OP_CUDA_FUNC_COMPLEX_TYPE(Op)                                        \
  template CUDA_LIB_EXPORT cudaError_t                                                                    \
  ElementwiseOpsTernaryCudaFunc<Op, Complex<float>, Complex<float>, Complex<float>>(                      \
    const size_t num, const Complex<float> *in0, const Complex<float> *in1, const Complex<float> *in2,    \
    Complex<float> *out, cudaStream_t cuda_stream);                                                       \
  template CUDA_LIB_EXPORT cudaError_t                                                                    \
  ElementwiseOpsTernaryCudaFunc<Op, Complex<double>, Complex<double>, Complex<double>>(                   \
    const size_t num, const Complex<double> *in0, const Complex<double> *in1, const Complex<double> *in2, \
    Complex<double> *out, cudaStream_t cuda_stream)

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ELEMENTWISE_OPS_COMMON_CUH_
