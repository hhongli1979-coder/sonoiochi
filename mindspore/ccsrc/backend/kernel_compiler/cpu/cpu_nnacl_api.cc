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
#include "backend/kernel_compiler/cpu/cpu_nnacl_api.h"

namespace mindspore {
namespace kernel {
#define NNACL_DEFINE_FUNC_PTR(func) func##Ptr func = nullptr;
NNACL_DEFINE_FUNC_PTR(DoSplit)
NNACL_DEFINE_FUNC_PTR(AdamFp32)
NNACL_DEFINE_FUNC_PTR(AdamDeltaFp32)
NNACL_DEFINE_FUNC_PTR(broadcast_to_int)
NNACL_DEFINE_FUNC_PTR(broadcast_to_float)
NNACL_DEFINE_FUNC_PTR(broadcast_to_bool)
NNACL_DEFINE_FUNC_PTR(ReluGrad)
NNACL_DEFINE_FUNC_PTR(Relu6Grad)
NNACL_DEFINE_FUNC_PTR(ElementAbsGrad)
NNACL_DEFINE_FUNC_PTR(SigmoidGrad)
NNACL_DEFINE_FUNC_PTR(TanhGrad)
NNACL_DEFINE_FUNC_PTR(Gather)
NNACL_DEFINE_FUNC_PTR(DoSlice)
NNACL_DEFINE_FUNC_PTR(DoSliceNoParallel)
NNACL_DEFINE_FUNC_PTR(DoStridedSliceGrad)
NNACL_DEFINE_FUNC_PTR(FastStride)
NNACL_DEFINE_FUNC_PTR(DoStridedSlice)
NNACL_DEFINE_FUNC_PTR(ElementOptAdd)
}  // namespace kernel
}  // namespace mindspore
