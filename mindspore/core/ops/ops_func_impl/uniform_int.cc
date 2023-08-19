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

#include "ops/ops_func_impl/uniform_int.h"

#include <memory>
#include <vector>

#include "abstract/dshape.h"
#include "base/base.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/shape_utils.h"
#include "utils/log_adapter.h"
#include "ir/primitive.h"

namespace mindspore::ops {
BaseShapePtr UniformIntRealFuncImpl::InferShape(const PrimitivePtr &,
                                                const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  if (base_shape->isa<abstract::DynamicSequenceShape>()) {
    return std::make_shared<abstract::TensorShape>(ShapeVector{abstract::TensorShape::kShapeRankAny});
  }

  auto shape_value = input_args[kInputIndex0]->GetValue();
  MS_EXCEPTION_IF_NULL(shape_value);
  auto array_res = GetArrayValue<int64_t>(shape_value);
  if (!array_res.has_value()) {
    return std::make_shared<abstract::TensorShape>(ShapeVector{abstract::TensorShape::kShapeRankAny});
  }
  auto shape_array = array_res.value();
  ShapeVector inferred_shape;
  inferred_shape.resize(shape_array.size());
  for (size_t i = 0; i < shape_array.size(); ++i) {
    if (shape_array.IsValueUnknown(i)) {
      inferred_shape[i] = abstract::TensorShape::kShapeDimAny;
    } else {
      inferred_shape[i] = shape_array[i];
    }
  }

  return std::make_shared<abstract::TensorShape>(inferred_shape);
}

int32_t UniformIntFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  const int64_t kMinInputNum = 3;
  const int64_t kMaxInputNum = 5;
  auto input_num = SizeToLong(input_args.size());
  MS_CHECK_VALUE(kMinInputNum <= input_num && input_num <= kMaxInputNum,
                 CheckAndConvertUtils::FormatCheckInRangeMsg("input numbers", input_num, kIncludeBoth,
                                                             {kMinInputNum, kMaxInputNum}, primitive));

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  auto minval_base_shape = input_args[kInputIndex1]->GetShape();
  MS_EXCEPTION_IF_NULL(minval_base_shape);
  const auto &minval_shape = minval_base_shape->GetShapeVector();

  if (!IsDynamic(minval_shape) && minval_shape.size() != 0) {
    MS_EXCEPTION(ValueError) << "For UniformInt, the min value should be a scalar tensor, while the shape is: "
                             << minval_shape;
  }

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  auto maxval_base_shape = input_args[kInputIndex2]->GetShape();
  MS_EXCEPTION_IF_NULL(maxval_base_shape);
  const auto &maxval_shape = maxval_base_shape->GetShapeVector();

  if (!IsDynamic(maxval_shape) && maxval_shape.size() != 0) {
    MS_EXCEPTION(ValueError) << "For UniformInt, the max value should be a scalar tensor, while the shape is: "
                             << maxval_shape;
  }
  return OP_CHECK_SUCCESS;
}
}  // namespace mindspore::ops
