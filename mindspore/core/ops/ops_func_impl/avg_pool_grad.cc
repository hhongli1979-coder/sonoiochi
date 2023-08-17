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

#include "ops/ops_func_impl/avg_pool_grad.h"

#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr AvgPoolGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  const auto prim_name = primitive->name();
  MS_LOG(INFO)<<"start"<<endl;
  auto x = input_args[kInputIndex0];
  MS_EXCEPTION_IF_NULL(x);
  auto base_shape = x->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  MS_LOG(INFO)<<"second"<<endl;
  const auto &in_shape = base_shape->GetShapeVector();
  std::vector<ShapeVector> out_shapes;

  // dynamic rank
  if (IsDynamicRank(in_shape)) {
    MS_LOG(INFO) << "loc";
    ShapeVector dyn_output(abstract::Shape::kShapeRankAny);
    MS_LOG(INFO) << "loc2";
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }

  // dynamic shape or fixed shape
  MS_CHECK_VALUE(in_shape.size() == 4, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                         "rank of x", SizeToLong(in_shape.size()), kEqual, 4, primitive));

  if (std::any_of(in_shape.begin(), in_shape.end(), [](int64_t a) { return a < -1; })) {
    MS_LOG(EXCEPTION) << "The dimension of the input shape should be greater than or equal to -1, but got(" << in_shape << ").";
  }

  return std::make_shared<abstract::Shape>(std::move(in_shape));
}

TypePtr AvgPoolGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto input_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(input_type);
  return input_type->Clone();
}

}  // namespace ops
}  // namespace mindspore
