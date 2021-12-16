/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "ops/unstack.h"

namespace mindspore {
namespace ops {
void Unstack::Init(const int64_t axis) { this->set_axis(axis); }
void Unstack::set_axis(const int64_t axis) { (void)AddAttr(kAxis, MakeValue(axis)); }
int64_t Unstack::get_axis() const { return GetValue<int64_t>(GetAttr(kAxis)); }
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args,
                                   int64_t axis) {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  std::vector<int64_t> infer_shape(x_shape.begin(), x_shape.begin() + axis);
  (void)infer_shape.insert(infer_shape.end(), x_shape.begin() + axis + 1, x_shape.end());
  return std::make_shared<abstract::Shape>(infer_shape);
}
TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args, int64_t axis) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto output_num = x_shape[LongToSize(axis)];
  (void)CheckAndConvertUtils::CheckInteger("output_num", output_num, kGreaterThan, 0, prim_name);
  auto output_valid_check = x_shape[LongToSize(axis)] - output_num;
  (void)CheckAndConvertUtils::CheckInteger("The dimension which to unstack divides output_num", output_valid_check,
                                           kEqual, 0, prim_name);
  auto tensor_type = input_args[0]->BuildType()->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(tensor_type);
  auto element = tensor_type->element();
  return element;
}
AbstractBasePtr UnstackInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  int64_t dim = SizeToLong(x_shape.size());
  int64_t axis = GetValue<int64_t>(primitive->GetAttr(kAxis));
  if (axis < 0) {
    axis = axis + dim;
  }
  auto output_num = x_shape[LongToSize(axis)];
  auto infer_shape = InferShape(primitive, input_args, axis);
  auto infer_type = InferType(primitive, input_args, axis);
  AbstractBasePtrList output;
  std::vector<abstract::BaseShapePtr> infer_shapes;
  std::vector<TypePtr> infer_types;
  for (int64_t i = 0; i != output_num; i++) {
    infer_shapes.push_back(infer_shape);
    infer_types.push_back(infer_type);
  }
  return abstract::MakeAbstract(std::make_shared<abstract::TupleShape>(infer_shapes), std::make_shared<Tuple>(infer_types));
}
REGISTER_PRIMITIVE_EVAL_IMPL(Unstack, prim::kPrimUnstack, UnstackInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
