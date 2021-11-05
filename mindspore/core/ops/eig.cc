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

#include "ops/eig.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr EigInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto input_x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, kInputIndex0);
  auto x_shape = input_x->shape();
  MS_EXCEPTION_IF_NULL(x_shape);
  auto const &x_shape_list = x_shape->shape();
  const size_t x_dim = x_shape_list.size();
  if (x_dim != 2) {
    MS_EXCEPTION(ValueError) << "x should be rank 2";
  }
  if (x_shape_list[0] != x_shape_list[1]) {
    MS_EXCEPTION(ValueError) << "x should be square";
  }
  auto compute_v = GetValue<bool>(primitive->GetAttr("eigenvectors"));
  std::vector<BaseShapePtr> shapes_list;
  if (compute_v) {
    ShapeVector val_shape_list = {x_shape_list[0], 2};
    (void)shapes_list.emplace_back(std::make_shared<abstract::Shape>(val_shape_list));
    (void)shapes_list.emplace_back(std::make_shared<abstract::Shape>(x_shape_list));
    return std::make_shared<abstract::TupleShape>(shapes_list);
  }
  else {
    ShapeVector val_shape_list = {};
    (void)shapes_list.emplace_back(std::make_shared<abstract::Shape>(val_shape_list));
    (void)shapes_list.emplace_back(std::make_shared<abstract::Shape>(x_shape_list));
    return std::make_shared<abstract::TupleShape>(shapes_list);
  } 
}

TuplePtr EigInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr &a) { return a == nullptr; })) {
    MS_LOG(EXCEPTION) << "nullptr";
  }
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), valid_types, primitive->name());
  std::vector<TypePtr> types_list = {input_args[kInputIndex0]->BuildType(), input_args[kInputIndex0]->BuildType()};
  return std::make_shared<Tuple>(types_list);
}
}  // namespace

AbstractBasePtr EigInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  const int64_t input_num = 1;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, op_name);
  auto infer_type = EigInferType(primitive, input_args);
  auto infer_shape = EigInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Eig, prim::kPrimEig, EigInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
