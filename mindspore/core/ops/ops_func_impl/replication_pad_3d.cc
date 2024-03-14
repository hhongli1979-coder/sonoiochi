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

#include "ops/ops_func_impl/replication_pad_3d.h"
#include <map>
#include <vector>
#include <memory>
#include <string>
#include <utility>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr ReplicationPad3dFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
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

  if (paddings.size() != 6) {
    MS_EXCEPTION(ValueError) << "The padding length should be 6, but got " << paddings.size();
  }
  if (x_rank != 4 && x_rank != 5) {
    MS_EXCEPTION(ValueError) << "input should be 4D or 5D, but got " << x_rank;
  }

  auto paddings_l = paddings[0];
  auto paddings_r = paddings[1];
  auto paddings_t = paddings[2];
  auto paddings_b = paddings[3];
  auto paddings_f = paddings[4];
  auto paddings_back = paddings[5];
  out_shape = x_shape;
  out_shape[x_rank - 3] = out_shape[x_rank - 3] + paddings_f + paddings_back;
  out_shape[x_rank - 2] = out_shape[x_rank - 2] + paddings_t + paddings_b;
  out_shape[x_rank - 1] = out_shape[x_rank - 1] + paddings_l + paddings_r;
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr ReplicationPad3dFuncImpl::InferType(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  return CheckAndConvertUtils::CheckSubClass("input_x", input_args[kInputIndex0]->GetType(), {kTensorType}, prim_name);
}
}  // namespace ops
}  // namespace mindspore
