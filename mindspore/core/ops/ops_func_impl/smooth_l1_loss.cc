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

#include "ops/ops_func_impl/smooth_l1_loss.h"
#include <algorithm>
#include <utility>
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr SmoothL1LossFuncImpl::InferShape(const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto prediction = input_args[kInputIndex0];
  auto target = input_args[kInputIndex1];
  abstract::CheckShapeSame(prim_name, prediction, target);

  auto prediction_shape = prediction->GetShape();
  auto target_shape = target->GetShape();
  auto reduction_opt = GetScalarValue<int64_t>(input_args[kInputIndex3]->GetValue());
  if (reduction_opt.has_value()) {
    mindspore::Reduction reduction = static_cast<mindspore::Reduction>(reduction_opt.value());
    if (reduction == Reduction::NONE) {
        return prediction_shape->Clone();
    } else {
        ShapeVector shape_out{};
        return std::make_shared<abstract::Shape>(shape_out);
    }
  } else {
    return std::make_shared<abstract::TensorShape>(std::vector<int64_t>{abstract::TensorShape::kShapeRankAny});
  }
}

TypePtr SmoothL1LossFuncImpl::InferType(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[kInputIndex0]->GetType()->Clone();
}
}  // namespace ops
}  // namespace mindspore

