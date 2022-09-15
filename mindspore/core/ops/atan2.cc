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

#include "ops/atan2.h"
#include <string>
#include <algorithm>
#include <memory>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr Atan2InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, prim_name);
  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto y = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  auto x_shape_ptr = x->shape();
  auto y_shape_ptr = y->shape();
  MS_EXCEPTION_IF_NULL(x_shape_ptr);
  MS_EXCEPTION_IF_NULL(y_shape_ptr);
  auto x_shape = x_shape_ptr->shape();
  auto y_shape = y_shape_ptr->shape();
  if (IsDynamicRank(x_shape) || IsDynamicRank(y_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{UNKNOWN_RANK});
  }
  if (x_shape.size() != y_shape.size()) {
    MS_EXCEPTION(RuntimeError) << "Rank of x(" << x_shape.size() << ") and y(" << y_shape.size()
                               << ") not equal, primitive name: " << prim_name << ".";
  }
  ShapeVector output_shape(x_shape.size());
  for (size_t i = 0; i < x_shape.size(); i++) {
    if (x_shape[i] != y_shape[i]) {
      if (x_shape[i] == UNKNOWN_DIM || y_shape[i] == UNKNOWN_DIM) {
        output_shape[i] = UNKNOWN_DIM;
      } else {
        MS_EXCEPTION(RuntimeError) << "The " << i << "th dim of x(" << x_shape[i] << ") and y(" << y_shape[i]
                                   << ") not equal.";
      }
    } else {
      output_shape[i] = x_shape[i];
    }
  }
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr Atan2InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto op_name = prim->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, input_num,
                                           op_name);
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x", input_args[0]->BuildType());
  (void)types.emplace("y", input_args[1]->BuildType());
  return CheckAndConvertUtils::CheckTensorTypeSame(types, common_valid_types, prim->name());
}
}  // namespace

MIND_API_OPERATOR_IMPL(Atan2, BaseOperator);
AbstractBasePtr Atan2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  auto base_type = Atan2InferType(primitive, input_args);
  auto base_shape = Atan2InferShape(primitive, input_args);
  return abstract::MakeAbstract(base_shape, base_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Atan2, prim::kPrimAtan2, Atan2Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
