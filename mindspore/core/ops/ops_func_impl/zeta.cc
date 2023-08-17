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

#include "ops/ops_func_impl/zeta.h"

#include <memory>
#include <vector>

#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/shape_utils.h"
#include "utils/log_adapter.h"
#include "ir/primitive.h"
#include "abstract/dshape.h"
#include "base/base.h"

namespace mindspore::ops {
BaseShapePtr ZetaFuncImpl::InferShape(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(x_base_shape);
  const auto &x_shape = x_base_shape->GetShapeVector();
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  auto q_base_shape = input_args[kInputIndex1]->GetShape();
  MS_EXCEPTION_IF_NULL(q_base_shape);
  const auto &q_shape = q_base_shape->GetShapeVector();

  if (IsDynamicRank(x_shape)) {
    return std::make_shared<abstract::Shape>(q_shape);
  }

  if (IsDynamicRank(q_shape)) {
    return std::make_shared<abstract::Shape>(x_shape);
  }

  MS_CHECK_VALUE(x_shape.size() == q_shape.size(),
                 CheckAndConvertUtils::FormatCheckIntegerMsg(SizeToLong(x_shape.size()), kEqual,
                                                             SizeToLong(q_shape.size()), primitive));

  ShapeVector res_shape;
  res_shape.reserve(x_shape.size());
  for (size_t i = 0; i < x_shape.size(); ++i) {
    if (x_shape[i] == q_shape[i] || q_shape[i] == Shape::kShapeDimAny) {
      res_shape.emplace(x_shape[i]);
    } else if (x_shape[i] == Shape::kShapeDimAny) {
      res_shape.emplace(q_shape[i]);
    } else {
      MS_LOG(EXCEPTION) << "For '" << prim_name << "', the " << idx << " dim is mismatch(x shape: " << x_shape
                        << ", q shape: " << q_shape << ")!";
    }
  }

  return std::make_shared<abstract::Shape>(res_shape);
}

TypePtr ZetaFuncImpl::InferType(const PrimitivePtr &, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(x_type);
  return x_type->Clone();
}
}  // namespace mindspore::ops
