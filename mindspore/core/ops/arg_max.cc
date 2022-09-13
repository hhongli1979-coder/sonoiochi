/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "ops/arg_max.h"

#include <set>
#include "mindapi/ir/type.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ArgMaxInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];

  int64_t dimension_value = -1;
  dimension_value = GetValue<int64_t>(primitive->GetAttr(kAxis));

  auto x_rank = SizeToLong(x_shape.size());
  CheckAndConvertUtils::CheckInRange<int64_t>("ArgMax dimension", dimension_value, kIncludeLeft, {-x_rank, x_rank},
                                              prim_name);
  dimension_value = dimension_value < 0 ? dimension_value + x_rank : dimension_value;
  std::vector<int64_t> out_shape;
  for (size_t i = 0; i < x_shape.size(); ++i) {
    if (SizeToLong(i) != dimension_value) {
      (void)out_shape.emplace_back(x_shape[i]);
    }
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr ArgMaxInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr &a) { return a == nullptr; })) {
    MS_LOG(EXCEPTION) << "For '" << prim->name()
                      << ", the input args used for infer shape and type is necessary, but missing it.";
  }
  const std::set<TypePtr> x_valid_types = {kFloat16, kFloat32, kFloat64, kInt8,   kInt16, kInt32,
                                           kInt64,   kUInt8,   kUInt16,  kUInt32, kUInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), x_valid_types, prim->name());

  auto dtype_attr = prim->GetAttr(kOutputType);
  MS_EXCEPTION_IF_NULL(dtype_attr);
  auto output_type = dtype_attr->cast<TypePtr>();
  const std::set<TypePtr> valid_types = {kInt32, kInt64};
  auto dtype_ret = CheckAndConvertUtils::CheckSubClass("dtype", output_type, valid_types, prim->name());
  return dtype_ret;
}
}  // namespace

AbstractBasePtr ArgMaxInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto types = ArgMaxInferType(primitive, input_args);
  auto shapes = ArgMaxInferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}

void ArgMax::set_axis(const int64_t axis) { (void)this->AddAttr(kAxis, api::MakeValue(axis)); }
void ArgMax::set_output_type(const TypeId output_type) {
  (void)this->AddAttr(kOutputType, api::Type::GetType(output_type));
}

int64_t ArgMax::get_axis() const { return GetValue<int64_t>(GetAttr(kAxis)); }
TypeId ArgMax::get_output_type() const {
  auto type_ptr = GetAttr(kOutputType)->cast<api::TensorTypePtr>()->element();
  return type_ptr->type_id();
}
MIND_API_OPERATOR_IMPL(ArgMax, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(ArgMax, prim::kPrimArgMax, ArgMaxInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore