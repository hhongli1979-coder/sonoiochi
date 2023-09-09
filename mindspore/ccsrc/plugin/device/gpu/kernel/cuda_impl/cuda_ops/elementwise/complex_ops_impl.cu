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
 * WITHType WARRANTIES OR CONDITIONS OF ANY KTypeD, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_func.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_common.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_impl.cuh"

template <typename Inp_t, typename Out_t>
struct UnaryFunc<ElementwiseOpType::kConj, Inp_t, Out_t> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Out_t operator()(const Inp_t val) const { return cuda::elementwise::Conj<Out_t>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kConj);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kConj);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kConj);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kConj);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kConj);
template <typename Inp_t, typename Out_t>
struct UnaryFunc<ElementwiseOpType::kReal, Inp_t, Out_t> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Out_t operator()(const Inp_t val) const { return cuda::elementwise::Real<Inp_t, Out_t>(val); }
};

// Complex<T> to T
#define REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(Op)                             \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, Complex<float>, float>(   \
    const size_t num, const Complex<float> *inp, float *out, cudaStream_t cuda_stream);          \
  template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsUnaryCudaFunc<Op, Complex<double>, double>( \
    const size_t num, const Complex<double> *inp, double *out, cudaStream_t cuda_stream)

REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kReal);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kReal);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kReal);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kReal);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(ElementwiseOpType::kReal);
template <typename Inp_t, typename Out_t>
struct UnaryFunc<ElementwiseOpType::kImag, Inp_t, Out_t> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Out_t operator()(const Inp_t val) const { return cuda::elementwise::Imag<Inp_t, Out_t>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kImag);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kImag);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kImag);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kImag);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(ElementwiseOpType::kImag);
template <typename Inp_t, typename Out_t>
struct UnaryFunc<ElementwiseOpType::kComplexAbs, Inp_t, Out_t> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Out_t operator()(const Inp_t val) const {
    return cuda::elementwise::Sqrt<Out_t>(val.real() * val.real() + val.imag() * val.imag());
  }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_MIX_COMPLEX_TYPE(ElementwiseOpType::kComplexAbs);

template <typename Inp_t, typename Out_t>
struct UnaryFunc<ElementwiseOpType::kCopy, Inp_t, Out_t> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Out_t operator()(const Inp_t val) const { return val; }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kCopy);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kCopy);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kCopy);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kCopy);