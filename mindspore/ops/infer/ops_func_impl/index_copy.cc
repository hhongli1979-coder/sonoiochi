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

#include "infer/ops_func_impl/index_copy.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/helper.h"
#include "mindspore/ops/op_def/math_ops.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
static inline void IsUnValidType(TypeId t) {
  static const std::set<TypeId> unvalid_types = {kNumberTypeComplex64, kNumberTypeComplex128};
  if (unvalid_types.find(t) != unvalid_types.end()) {
    MS_EXCEPTION(TypeError)
      << "For primitive[IndexCopy], the input argument must not be a type of{Complex64, Complex128}, and got "
      << TypeIdToString(t) << ".";
  }
}

BaseShapePtr IndexCopyFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  auto x_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  auto y_shape = input_args[kInputIndex3]->GetShape()->GetShapeVector();
  auto dim = GetScalarValue<int64_t>(input_args[kIndex1]->GetValue());
  int64_t input_rank = SizeToLong(x_shape.size());
  int64_t source_rank = SizeToLong(y_shape.size());
  ShapeVector out_shape(y_shape.size(), -1);

  if (IsDynamicRank(x_shape)) {
    if (IsDynamicRank(y_shape)) {
      return std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeRankAny});
    } else {
      if (!dim.has_value()) {
        return std::make_shared<abstract::Shape>(out_shape);
      }
      auto dim_value = dim.value() < 0 ? dim.value() + input_rank : dim.value();
      for (int64_t i = 0; i < source_rank; i++) {
        if (i == dim_value) {
          continue;
        }
        out_shape[i] = y_shape[i];
      }
      return std::make_shared<abstract::Shape>(out_shape);
    }
  }

  if (IsDynamicRank(y_shape) || !dim.has_value()) return std::make_shared<abstract::Shape>(x_shape);
  auto dim_value = dim.value() < 0 ? dim.value() + input_rank : dim.value();
  for (int64_t i = 0; i < input_rank; i++) {
    if (i == dim_value) {
      out_shape[i] = x_shape[i];
      continue;
    }
    out_shape[i] = x_shape[i] == abstract::Shape::kShapeDimAny ? y_shape[i] : x_shape[i];
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr IndexCopyFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  const auto input_type = input_args[kInputIndex0]->GetType();
  auto element = input_type->cast<TensorTypePtr>()->element();
  MS_EXCEPTION_IF_NULL(element);
  auto input_type_id = element->type_id();
  IsUnValidType(input_type_id);
  return input_args[kIndex0]->GetType();
}

}  // namespace ops
}  // namespace mindspore
