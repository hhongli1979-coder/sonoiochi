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
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_func.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_common.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_impl.cuh"

template <typename In0_t, typename In1_t, typename In2_t, typename Out_t>
struct TernaryFunc<ElementwiseOpType::kBCEWithLogitsLoss, In0_t, In1_t, In2_t, Out_t> {
  __device__ __host__ __forceinline__ TernaryFunc() {}
  __device__ __forceinline__ Out_t operator()(In0_t predict, In1_t target, In2_t shape_broadcasted) const {
    In0_t max_value = -predict;
    max_value = max_value > static_cast<In0_t>(0) ? max_value : static_cast<In0_t>(0);
    const In0_t log_weight = (shape_broadcasted - static_cast<In0_t>(1)) * target + static_cast<In0_t>(1);
    return (static_cast<In0_t>(1) - target) * predict +
           log_weight * (log(exp(-max_value) + exp(-predict - max_value)) + max_value);
  }
};

template <>
struct TernaryFunc<ElementwiseOpType::kBCEWithLogitsLoss, half, half, half, half> {
  __device__ __host__ __forceinline__ TernaryFunc() {}
  __device__ __forceinline__ half operator()(half predict, half target, half shape_broadcasted) const {
    half max_value = -predict;
    max_value = max_value > static_cast<half>(0) ? max_value : static_cast<half>(0);
    const half log_weight = (shape_broadcasted - static_cast<half>(1)) * target + static_cast<half>(1);
    return (static_cast<half>(1) - target) * predict +
           log_weight * (hlog(hexp(-max_value) + hexp(-predict - max_value)) + max_value);
  }
};

REGISTER_ELEMENTWISE_TERNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kBCEWithLogitsLoss);
