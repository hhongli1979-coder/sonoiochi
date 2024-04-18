/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/internal/quant_batch_matmul.h"

#include <memory>

#include "plugin/device/ascend/kernel/internal/internal_kernel_utils.h"

namespace mindspore {
namespace kernel {
internal::OpParamPtr InternalQuantBatchMatmul::CreateOpParam(const std::vector<KernelTensor *> &inputs,
                                                             const std::vector<KernelTensor *> &outputs) {
  auto param_ptr = std::make_shared<internal::OpParam>();
  param_ptr->opId = internal::OpId::MatMul;
  bool transpose_x1 = false;
  bool transpose_x2 = false;
  transpose_x1 = static_cast<bool>(inputs[kIndex5]->GetValueWithCheck<bool>());
  transpose_x2 = static_cast<bool>(inputs[kIndex6]->GetValueWithCheck<bool>());

  bool has_bias = !(inputs[kIndex4]->GetType()->isa<TypeNone>());
  internal::MatMulParam op_param = {transpose_x1, transpose_x2, {0, 0, 0}, has_bias, true};
  param_ptr->specificParam = op_param;
  return param_ptr;
}

void InternalQuantBatchMatmul::SetInOutIdx() {
  inputsIdxMap_[kIndex0] = kIndex0;  // x1
  inputsIdxMap_[kIndex1] = kIndex1;  // x2
  inputsIdxMap_[kIndex2] = kIndex3;  // scale
                                     // offset: unused
  inputsIdxMap_[kIndex4] = kIndex2;  // bias

  outputsIdxMap_[kIndex0] = kIndex0;
}

uint64_t InternalQuantBatchMatmul::GenTilingCacheKey(const std::vector<KernelTensor *> &inputs,
                                                     const std::vector<KernelTensor *> &outputs) {
  // User defined CacheKey, the inputs should include all the factors which will affect tiling result.
  return TilingCacheMgr::GetInstance().GenTilingCacheKey(
    kernel_name_, inputs[kIndex0]->GetShapeVector(), inputs[kIndex0]->dtype_id(), inputs[kIndex1]->GetShapeVector(),
    inputs[kIndex1]->dtype_id(), inputs[kIndex2]->GetShapeVector(), inputs[kIndex2]->dtype_id(),
    inputs[kIndex3]->GetShapeVector(), inputs[kIndex3]->dtype_id(), inputs[kIndex4]->GetShapeVector(),
    inputs[kIndex4]->dtype_id());
}

MS_INTERNAL_KERNEL_FACTORY_REG(QuantBatchMatmul, InternalQuantBatchMatmul);
}  // namespace kernel
}  // namespace mindspore
