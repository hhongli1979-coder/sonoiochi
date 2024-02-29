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
#include "ops/ops_func_impl/pad.h"
#include <map>
#include <vector>
#include <memory>
#include <string>
#include <utility>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {

void CheckPaddings(size_t x_rank, const ArrayValue<int64_t> &paddings) {
  if (paddings.size() != 2 * x_rank) {
    MS_EXCEPTION(ValueError) << "For 'Pad', the length of 'paddings' must be equal to the rank of 'input_x', but got "
                             << paddings.size() << " vs " << 2 * x_rank;
  }
  for (size_t i = 0; i < paddings.size(); ++i) {
    if (paddings[i] < 0) {
      MS_EXCEPTION(ValueError) << "For 'Pad', all elements of 'paddings' must be >= 0, but got paddings[" << i
                               << "] = " << paddings[i];
    }
  }
}

BaseShapePtr PadFuncImpl::InferShape(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(prim);
  auto x_base_shape = input_args[kInputIndex0]->GetShape();
  auto x_shape = x_base_shape->GetShapeVector();
  // Rank of input x is unknown
  if (std::any_of(x_shape.begin(), x_shape.end(), [](int64_t val) { return val < -1; })) {
    return std::make_shared<abstract::Shape>(x_shape);
  }
  // Rank of input x is known, but may has unknown dimension on some axes
  auto x_rank = x_shape.size();
  auto paddings_opt = GetArrayValue<int64_t>(input_args[kInputIndex1]);
  ShapeVector out_shape;
  if (!paddings_opt.has_value()) {
    out_shape.resize(x_rank, abstract::Shape::kShapeDimAny);
    return std::make_shared<abstract::Shape>(std::move(out_shape));
  }
  auto paddings = paddings_opt.value();
  CheckPaddings(x_rank, paddings);
  for (size_t i = 0; i < x_rank; ++i) {
    auto sh = x_shape[i];
    if (x_shape[i] >= 0) {
      sh += (paddings[2 * i] + paddings[2 * i + 1]);
    }
    out_shape.push_back(sh);
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr PadFuncImpl::InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  return CheckAndConvertUtils::CheckSubClass("input_x", input_args[kInputIndex0]->GetType(), {kTensorType}, prim_name);
}
}  // namespace mindspore::ops
