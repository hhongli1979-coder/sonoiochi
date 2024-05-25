/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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
#include <memory>
#include "plugin/device/ascend/kernel/internal/matmul_add_rms_norm.h"
#include "plugin/device/ascend/kernel/internal/internal_kernel_utils.h"
#include "param/matmul_rmsnorm_param.h"

namespace mindspore {
namespace kernel {
internal::OpParamPtr InternalMatmulAddRmsNorm::CreateOpParam(const std::vector<KernelTensor *> &inputs,
                                                       const std::vector<KernelTensor *> &outputs) {
  auto param_ptr = std::make_shared<internal::MatmulAddRmsNormParam>();
  // setup param from inputs
  internal::MatMulParam matmul_param;
  bool transpose_a = primitive_->HasAttr("trans_a") ? GetValue<bool>(primitive_->GetAttr("trans_a")) : false;
  bool transpose_b = primitive_->HasAttr("trans_b") ? GetValue<bool>(primitive_->GetAttr("trans_b")) : true;
  auto value_str = primitive_->GetAttr("eps");
  MS_EXCEPTION_IF_NULL(value_str);
  float eps = GetValue<float>(value_str);
  param_ptr->eps = eps;

  auto shape_a = inputs[kIndex0]->GetShapeVector();
  auto shape_b = inputs[kIndex1]->GetShapeVector();
  int m = (!transpose_a) ? shape_a[kIndex0] : shape_a[kIndex1];
  int k = (!transpose_a) ? shape_a[kIndex1] : shape_a[kIndex0];
  int n = (!transpose_b) ? shape_b[kIndex1] : shape_b[kIndex0];

  matmul_param = {
    transpose_a,  // transposeA
    transpose_b,  // transposeB
    {m, k, n},    // oriShape
    false,        // withBias
    false,        // enDequant
    0,            // tilingN
    0,            // tilingK
    false,        // enShuffleK
  };
  param_ptr->specificParam = matmul_param;
  param_ptr->opId = internal::OpId::MatmulAddRmsNorm;
  return std::static_pointer_cast<internal::OpParam>(param_ptr);
}

void InternalMatmulAddRmsNorm::SetInOutIdx() {
  inputsIdxMap_[kIndex0] = kIndex0;
  inputsIdxMap_[kIndex1] = kIndex1;
  inputsIdxMap_[kIndex2] = kIndex2;
  inputsIdxMap_[kIndex3] = kIndex3;
  outputsIdxMap_[kIndex0] = kIndex0;
  outputsIdxMap_[kIndex1] = kIndex1;
  outputsIdxMap_[kIndex2] = kIndex2;
}

uint64_t InternalMatmulAddRmsNorm::GenTilingCacheKey(const std::vector<KernelTensor *> &inputs,
                                              const std::vector<KernelTensor *> &outputs) {
  // User defined CacheKey, the inputs should include all the factors which will affect tiling result.
  return TilingCacheMgr::GetInstance().GenTilingCacheKey(
    kernel_name_, inputs[kIndex0]->GetShapeVector(), inputs[kIndex0]->dtype_id(), inputs[kIndex1]->GetShapeVector(),
    inputs[kIndex1]->dtype_id(), inputs[kIndex2]->GetShapeVector(), inputs[kIndex2]->dtype_id(),
    inputs[kIndex3]->GetShapeVector(), inputs[kIndex3]->dtype_id());
}

MS_INTERNAL_KERNEL_FACTORY_REG(MatmulAddRmsNorm, InternalMatmulAddRmsNorm);
}  // namespace kernel
}  // namespace mindspore
