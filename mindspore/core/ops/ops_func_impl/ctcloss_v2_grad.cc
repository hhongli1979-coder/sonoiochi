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
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ops/ops_func_impl/ctcloss_v2_grad.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
abstract::TupleShapePtr CTCLossV2GradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  constexpr size_t kLenLogProbs = 3;
  auto prim_name = primitive->name();
  auto log_probs_shape = input_args[1]->GetShape()->GetShapeVector();

  if (IsDynamicRank(log_probs_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{
      abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny});
  }
  (void)CheckAndConvertUtils::CheckValue("dim of log_probs", log_probs_shape.size(), kEqual, kLenLogProbs, prim_name);
  int64_t T = log_probs_shape[kIndex0];
  int64_t N = log_probs_shape[kIndex1];
  int64_t C = log_probs_shape[kIndex2];
  ShapeVector output_shape = {T, N, C};
  return std::make_shared<abstract::Shape>(output_shape);
}

TuplePtr CTCLossV2GradFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto name = primitive->name();
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64};
  std::map<std::string, TypePtr> types;
  MS_EXCEPTION_IF_NULL(input_args[0]);
  MS_EXCEPTION_IF_NULL(input_args[1]);
  (void)types.emplace("grad_out", input_args[0]->GetType());
  (void)types.emplace("log_probs", input_args[1]->GetType());
  auto out_type = CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, name);
  return out_type;
}
}  // namespace ops
}  // namespace mindspore
