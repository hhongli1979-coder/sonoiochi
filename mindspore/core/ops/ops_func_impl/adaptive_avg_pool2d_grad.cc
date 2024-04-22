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
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ops/ops_func_impl/adaptive_avg_pool2d_grad.h"

#include <set>
#include <utility>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
BaseShapePtr AdaptiveAvgPool2DGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                       const std::vector<AbstractBasePtr> &input_args) const {
  auto orig_input_shape = GetShapeValue(primitive, input_args[kIndex1]);
  constexpr std::pair<int64_t, int64_t> kInputRankRange = {3, 4};
  if (!IsDynamicRank(orig_input_shape)) {
    const int64_t orig_input_shape_shape = SizeToLong(orig_input_shape.size());
    CheckAndConvertUtils::CheckInRange("length of orig_input_shape", orig_input_shape_shape, kIncludeBoth,
                                       kInputRankRange, kNameAdaptiveAvgPool2DGrad);
  }
  return std::make_shared<abstract::Shape>(orig_input_shape);
}

TypePtr AdaptiveAvgPool2DGradFuncImpl::InferType(const PrimitivePtr &,
                                                 const std::vector<AbstractBasePtr> &input_args) const {
  auto input_grad_dtype = input_args[0]->GetType();
  const std::set<TypePtr> input_grad_valid = {kFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_grad", input_grad_dtype, input_grad_valid,
                                                   kNameAdaptiveAvgPool2DGrad);
  return input_grad_dtype;
}
}  // namespace ops
}  // namespace mindspore
