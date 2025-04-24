/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_MLA_KERNEL_H_
#define MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_MLA_KERNEL_H_
#include <map>
#include <vector>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "mindspore/ops/op_def/op_name.h"
#include "ops/ops_func_impl/op_func_impl.h"

namespace mindspore {
namespace ops {
enum MlaKernelInputIndex : size_t {
  kMlaKernelInputQueryIndex = 0,
  kMlaKernelInputQropeIndex,
  kMlaKernelInputKvCacheIndex,
  kMlaKernelInputKropeIndex,
  kMlaKernelInputBlockTablesIndex,
  kMlaKernelInputAttnMaskIndex,
  kMlaKernelInputDeqScaleQkIndex,
  kMlaKernelInputDeqScalePvIndex,
  kMlaKernelInputQueryLensIndex,
  kMlaKernelInputContextLensIndex,
  kMlaKernelInputNumHeadIndex,
  kMlaKernelInputScaleValueIndex,
  kMlaKernelInputNumKVHeadIndex,
  kMlaKernelInputMaskModeIndex,
  kMlaKernelInputIsRingIndex,
  kMlaKernelInputsNum
};

class OPS_API MlaKernelFuncImpl : public OpFuncImpl {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;
  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_MLA_KERNEL_H_
