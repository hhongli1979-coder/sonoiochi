/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <vector>
#include <map>
#include <set>
#include <string>

#include "ops/betainc.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto a_shape = input_args[0]->BuildShape();
  auto a_shape_ptr = a_shape->cast<abstract::ShapePtr>();
  auto b_shape = input_args[1]->BuildShape();
  auto b_shape_ptr = b_shape->cast<abstract::ShapePtr>();
  auto x_shape = input_args[2]->BuildShape();
  auto x_shape_ptr = x_shape->cast<abstract::ShapePtr>();
  if (*a_shape_ptr != *b_shape_ptr) {
    MS_EXCEPTION(ValueError) << primitive->name() << "shape of b " << b_shape->ToString()
                             << " are not consistent with the shape a " << a_shape->ToString() << " .";
  }
  if (*a_shape_ptr != *x_shape_ptr) {
    MS_EXCEPTION(ValueError) << primitive->name() << "shape of x" << x_shape->ToString()
                             << " are not consistent with the shape a " << a_shape->ToString() << " .";
  }
  return a_shape_ptr;
}
TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64};
  auto input_a = input_args[0]->BuildType();
  auto input_b = input_args[1]->BuildType();
  auto input_x = input_args[2]->BuildType();
  std::map<std::string, TypePtr> args_type;
  (void)args_type.insert({"a", input_a});
  (void)args_type.insert({"b", input_b});
  (void)args_type.insert({"x", input_x});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args_type, valid_types, primitive->name());
  return input_a;
}
}  // namespace

AbstractBasePtr BetaincInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = InferType(primitive, input_args);
  auto infer_shape = InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(Betainc, prim::kPrimBetainc, BetaincInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
