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

#include "plugin/device/ascend/kernel/internal/cast.h"
#include <memory>
#include "plugin/device/ascend/kernel/internal/internal_kernel_utils.h"
#include "include/param/cast_param.h"

namespace mindspore {
namespace kernel {
internal::OpParamPtr InternalCast::CreateOpParam(const std::vector<KernelTensor *> &inputs,
                                                 const std::vector<KernelTensor *> &outputs) {
  auto in_dtype = InternalKernelUtils::ToInternalDType(inputs[0]->dtype_id());
  auto out_dtype = InternalKernelUtils::ToInternalDType(outputs[0]->dtype_id());

  if (in_dtype == AsdOps::TensorDType::TENSOR_DTYPE_BF16 || out_dtype == AsdOps::TensorDType::TENSOR_DTYPE_BF16) {
    auto internal_cast_param = std::make_shared<internal::CastParam>();
    internal_cast_param->in_dtype_ = in_dtype;
    internal_cast_param->out_dtype_ = out_dtype;
    internal_cast_param->opId = internal::OpId::Cast;
    return std::static_pointer_cast<internal::OpParam>(internal_cast_param);
  }

  internal::OpParamPtr asd_cast_param = std::make_shared<internal::OpParam>();
  asd_cast_param->opId = internal::OpId::Cast;
  internal::ElewiseParam op_param;
  op_param.elewiseType = internal::ElewiseParam::ELEWISE_CAST;
  op_param.outTensorType = out_dtype;
  asd_cast_param->specificParam = op_param;
  return std::static_pointer_cast<internal::OpParam>(asd_cast_param);
}

void InternalCast::SetInOutIdx() {
  inputsIdxMap_[0] = 0;
  outputsIdxMap_[0] = 0;
}

uint64_t InternalCast::GenTilingCacheKey(const std::vector<KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &outputs) {
  // User defined CacheKey, the inputs should include all the factors which will affect tiling result.
  return TilingCacheMgr::GetInstance().GenTilingCacheKey(kernel_name_, inputs[0]->GetShapeVector(),
                                                         inputs[0]->dtype_id(), outputs[0]->GetShapeVector(),
                                                         outputs[0]->dtype_id());
}
MS_INTERNAL_KERNEL_FACTORY_REG(Cast, InternalCast);
}  // namespace kernel
}  // namespace mindspore
