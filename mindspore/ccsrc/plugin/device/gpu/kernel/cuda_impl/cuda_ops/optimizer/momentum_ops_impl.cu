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
 * WITHType WARRANTIES OR CONDITIONS OF ANY KTypeD, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/optimizer/optimizer_ops_common.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/optimizer/optimizer_ops_impl.cuh"

template <typename T, typename S, typename G>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentum, T, S, G> {
  const S *learning_rate_;
  const S *momentum_;
  TernaryInBinaryOutFunc(const std::vector<S *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
  }
  __device__ __host__ __forceinline__ TernaryInBinaryOutFunc() {}
  __device__ __forceinline__ void operator()(T *variable, T *accumulation, const G *gradient) const {
    accumulation[0] = momentum_[0] * accumulation[0] + gradient[0];
    variable[0] -= learning_rate_[0] * accumulation[0];
  }
};

template <typename T, typename S, typename G>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentumNesterov, T, S, G> {
  const S *learning_rate_;
  const S *momentum_;
  TernaryInBinaryOutFunc(const std::vector<S *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
  }
  __device__ __host__ __forceinline__ TernaryInBinaryOutFunc() {}
  __device__ __forceinline__ void operator()(T *variable, T *accumulation, const G *gradient) const {
    accumulation[0] = momentum_[0] * accumulation[0] + gradient[0];
    variable[0] -= gradient[0] * learning_rate_[0] + accumulation[0] * momentum_[0] * learning_rate_[0];
  }
};

template <>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentum, half, float, half> {
  const float *learning_rate_;
  const float *momentum_;
  TernaryInBinaryOutFunc(const std::vector<float *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
  }
  __device__ __forceinline__ void operator()(half *variable, half *accumulation, const half *gradient) const {
    accumulation[0] = __float2half(momentum_[0]) * accumulation[0] + gradient[0];
    variable[0] -= __float2half(learning_rate_[0]) * accumulation[0];
  }
};

template <>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentumNesterov, half, float, half> {
  const float *learning_rate_;
  const float *momentum_;
  TernaryInBinaryOutFunc(const std::vector<float *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
  }
  __device__ __forceinline__ void operator()(half *variable, half *accumulation, const half *gradient) const {
    accumulation[0] = __float2half(momentum_[0]) * accumulation[0] + gradient[0];
    variable[0] -= gradient[0] * __float2half(learning_rate_[0]) +
                   accumulation[0] * __float2half(momentum_[0]) * __float2half(learning_rate_[0]);
  }
};

template <>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentum, float, float, half> {
  const float *learning_rate_;
  const float *momentum_;
  TernaryInBinaryOutFunc(const std::vector<float *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
  }
  __device__ __forceinline__ void operator()(float *variable, float *accumulation, const half *gradient) const {
    accumulation[0] = momentum_[0] * accumulation[0] + __half2float(gradient[0]);
    variable[0] -= learning_rate_[0] * accumulation[0];
  }
};

template <>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentumNesterov, float, float, half> {
  const float *learning_rate_;
  const float *momentum_;
  TernaryInBinaryOutFunc(const std::vector<float *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
  }
  __device__ __forceinline__ void operator()(float *variable, float *accumulation, const half *gradient) const {
    accumulation[0] = momentum_[0] * accumulation[0] + __half2float(gradient[0]);
    variable[0] -= __half2float(gradient[0]) * learning_rate_[0] + accumulation[0] * momentum_[0] * learning_rate_[0];
  }
};

template <typename T, typename S, typename G>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentumWeightDecayScale, T, S, G> {
  const S *learning_rate_;
  const S *momentum_;
  const S *weight_decay_;
  const S *scale_;
  TernaryInBinaryOutFunc(const std::vector<S *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
    this->weight_decay_ = scalars[2];
    this->scale_ = scalars[3];
  }
  __device__ __forceinline__ void operator()(T *variable, T *accumulation, const G *gradient) const {
    T grad = (variable[0] * weight_decay_[0] + static_cast<T>(gradient[0])) * scale_[0];
    accumulation[0] = momentum_[0] * accumulation[0] + grad;
    variable[0] -= learning_rate_[0] * accumulation[0];
  }
};

template <>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentumWeightDecayScale, half, float, half> {
  const float *learning_rate_;
  const float *momentum_;
  const float *weight_decay_;
  const float *scale_;
  TernaryInBinaryOutFunc(const std::vector<float *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
    this->weight_decay_ = scalars[2];
    this->scale_ = scalars[3];
  }
  __device__ __forceinline__ void operator()(half *variable, half *accumulation, const half *gradient) const {
    half grad = (variable[0] * __float2half(weight_decay_[0]) + gradient[0]) * __float2half(scale_[0]);
    accumulation[0] = __float2half(momentum_[0]) * accumulation[0] + grad;
    variable[0] -= __float2half(learning_rate_[0]) * accumulation[0];
  }
};

template <typename T, typename S, typename G>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentumScale, T, S, G> {
  const S *learning_rate_;
  const S *momentum_;
  const S *scale_;
  TernaryInBinaryOutFunc(const std::vector<S *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
    this->scale_ = scalars[2];
  }
  __device__ __forceinline__ void operator()(T *variable, T *accumulation, const G *gradient) const {
    accumulation[0] = momentum_[0] * accumulation[0] + static_cast<T>(gradient[0]) * scale_[0];
    variable[0] -= learning_rate_[0] * accumulation[0];
  }
};

template <>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentumScale, half, float, half> {
  const float *learning_rate_;
  const float *momentum_;
  const float *scale_;
  TernaryInBinaryOutFunc(const std::vector<float *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
    this->scale_ = scalars[2];
  }
  __device__ __forceinline__ void operator()(half *variable, half *accumulation, half *gradient) const {
    accumulation[0] = __float2half(momentum_[0]) * accumulation[0] + gradient[0] * __float2half(scale_[0]);
    variable[0] -= __float2half(learning_rate_[0]) * accumulation[0];
  }
};

template <typename T, typename S, typename G>
struct TernaryInBinaryOutFunc<OptimizerOpType::kMomentumWeightDecay, T, S, G> {
  const S *learning_rate_;
  const S *momentum_;
  const S *weight_decay_;
  TernaryInBinaryOutFunc(const std::vector<S *> &scalars) {
    this->learning_rate_ = scalars[0];
    this->momentum_ = scalars[1];
    this->weight_decay_ = scalars[2];
  }
  __device__ __forceinline__ void operator()(T *variable, T *accumulation, const G *gradient) const {
    T grad = variable[0] * weight_decay_[0] + static_cast<T>(gradient[0]);
    accumulation[0] = momentum_[0] * accumulation[0] + grad;
    variable[0] -= learning_rate_[0] * accumulation[0];
  }
};
REGISTER_OPTIMIZER_OP_CUDA_FUNC_FLOAT_TYPE(OptimizerOpType::kMomentum);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_INT_TYPE(OptimizerOpType::kMomentum);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_UINT_TYPE(OptimizerOpType::kMomentum);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentum, half, float, half);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentum, float, float, half);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentum, Complex<float>, Complex<float>, Complex<float>);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentum, Complex<double>, Complex<double>, Complex<double>);

REGISTER_OPTIMIZER_OP_CUDA_FUNC_FLOAT_TYPE(OptimizerOpType::kMomentumNesterov);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_INT_TYPE(OptimizerOpType::kMomentumNesterov);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_UINT_TYPE(OptimizerOpType::kMomentumNesterov);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumNesterov, half, float, half);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumNesterov, float, float, half);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumNesterov, Complex<float>, Complex<float>,
                                     Complex<float>);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumNesterov, Complex<double>, Complex<double>,
                                     Complex<double>);

REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumWeightDecayScale, float, float, float);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumWeightDecayScale, float, float, half);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumWeightDecayScale, half, half, half);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumWeightDecayScale, half, float, half);

REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumWeightDecay, float, float, float);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumWeightDecay, float, float, half);

REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumScale, float, float, float);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumScale, float, float, half);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumScale, half, half, half);
REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(OptimizerOpType::kMomentumScale, half, float, half);
