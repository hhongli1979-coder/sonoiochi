/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CPU_NNACL_API_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CPU_NNACL_API_H_

#include "nnacl/split_parameter.h"
#include "nnacl/slice_parameter.h"
#include "nnacl/strided_slice_parameter.h"
#include "nnacl/broadcast_to_parameter.h"
#include "nnacl/arithmetic.h"

namespace mindspore {
namespace kernel {
using DoSplitPtr = int (*)(void *, void **, const int *, int, int, SplitParameter *, int);
using AdamFp32Ptr = int (*)(float *, float *, float *, float, float, float, float, const float *, size_t, size_t, bool);
using AdamDeltaFp32Ptr = int (*)(float *, float *, float *, float, float, float, float, const float *, size_t, size_t,
                                 bool);
using broadcast_to_intPtr = int (*)(const int *, BroadcastShapeInfo *, int *);
using broadcast_to_floatPtr = int (*)(const float *, BroadcastShapeInfo *, float *);
using broadcast_to_boolPtr = int (*)(const bool *, BroadcastShapeInfo *, bool *);
using ReluGradPtr = int (*)(const float *, const float *, size_t, float *);
using Relu6GradPtr = int (*)(const float *, const float *, size_t, float *);
using ElementAbsGradPtr = int (*)(const float *, const float *, float *, int);
using SigmoidGradPtr = int (*)(const float *, const float *, size_t, float *);
using TanhGradPtr = int (*)(const float *, const float *, size_t, float *);
using GatherPtr = int (*)(const void *, int, int, int, const int *, int, void *, int);
using DoSlicePtr = void (*)(const void *, void *, SliceParameter *, int, int);
using DoSliceNoParallelPtr = void (*)(const void *, void *, SliceParameter *, int);
using DoStridedSliceGradPtr = int (*)(const float *, float *, const int *, StridedSliceParameter *);
using FastStridePtr = void (*)(const uint8_t *, uint8_t *, int, int, size_t, size_t, size_t);
using DoStridedSlicePtr = int (*)(const void *, void *, StridedSliceParameter *);
using ElementOptAddPtr = int (*)(const float *, const float *, float *, int, const ArithmeticParameter *);

#define NNACL_DECLARE_FUNC_PTR(func) extern func##Ptr func;
NNACL_DECLARE_FUNC_PTR(DoSplit)
NNACL_DECLARE_FUNC_PTR(AdamFp32)
NNACL_DECLARE_FUNC_PTR(AdamDeltaFp32)
NNACL_DECLARE_FUNC_PTR(broadcast_to_int)
NNACL_DECLARE_FUNC_PTR(broadcast_to_float)
NNACL_DECLARE_FUNC_PTR(broadcast_to_bool)
NNACL_DECLARE_FUNC_PTR(ReluGrad)
NNACL_DECLARE_FUNC_PTR(Relu6Grad)
NNACL_DECLARE_FUNC_PTR(ElementAbsGrad)
NNACL_DECLARE_FUNC_PTR(SigmoidGrad)
NNACL_DECLARE_FUNC_PTR(TanhGrad)
NNACL_DECLARE_FUNC_PTR(Gather)
NNACL_DECLARE_FUNC_PTR(DoSlice)
NNACL_DECLARE_FUNC_PTR(DoSliceNoParallel)
NNACL_DECLARE_FUNC_PTR(DoStridedSliceGrad)
NNACL_DECLARE_FUNC_PTR(FastStride)
NNACL_DECLARE_FUNC_PTR(DoStridedSlice)
NNACL_DECLARE_FUNC_PTR(ElementOptAdd)
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CPU_NNACL_API_H_
