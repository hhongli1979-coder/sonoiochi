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

template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kAsinGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const {
    return dout / cuda::elementwise::Conj<Out_t>(cuda::elementwise::Sqrt<Out_t>(In0_t(1.0) - input * input));
  }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAsinGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAsinGrad);
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kACosGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const {
    return -dout / cuda::elementwise::Conj<Out_t>(cuda::elementwise::Sqrt<Out_t>(In0_t(1.0) - input * input));
  }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kACosGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kACosGrad);
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kAtanGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const {
    return dout / cuda::elementwise::Conj<Out_t>(Out_t(1.0) + input * input);
  }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAtanGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAtanGrad);
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kAsinhGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const {
    return dout / cuda::elementwise::Conj<Out_t>(cuda::elementwise::Cosh<Out_t>(input));
  }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAsinhGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAsinhGrad);

template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kAcoshGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const {
    float inputf = static_cast<float>(input);
    Out_t sinhy = static_cast<Out_t>(sinhf(inputf));
    return dout / sinhy;
  }
};

template <>
struct BinaryFunc<ElementwiseOpType::kAcoshGrad, double, double, double> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE double operator()(const double input, const double dout) const {
    double inputf = static_cast<double>(input);
    double sinhy = static_cast<double>(sinhf(inputf));
    return dout / sinhy;
  }
};

template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kAcoshGrad, Complex<In0_t>, Complex<In1_t>, Complex<Out_t>> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Complex<Out_t> operator()(const Complex<In0_t> input, const Complex<In1_t> dout) const {
    Complex<Out_t> sinhy = sinh(input);
    sinhy = Complex<Out_t>(sinhy.real(), -sinhy.imag());
    return dout / sinhy;
  }
};

REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAcoshGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAcoshGrad);
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kTanhGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const { return dout * (Out_t(1.0) - input * input); }
};

REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kTanhGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kTanhGrad);
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kSqrtGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const {
    return dout / (Out_t(2.0) * cuda::elementwise::Conj<Out_t>(input));
  }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSqrtGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSqrtGrad);
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kRsqrtGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const {
    return cuda::elementwise::Conj<Out_t>(Out_t(-0.5) * input * input * input * dout);
  }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kRsqrtGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kRsqrtGrad);
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kReciprocalGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const { return Out_t(-1.0) * input * input * dout; }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kReciprocalGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kReciprocalGrad);
