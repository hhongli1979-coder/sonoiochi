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

#include <set>
#include "ops/arg_min.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ArgMinInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto axis = GetValue<int64_t>(primitive->GetAttr(kAxis));
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto x_rank = SizeToLong(x_shape.size());
  CheckAndConvertUtils::CheckInRange<int64_t>("argmax axis", axis, kIncludeLeft, {-x_rank, x_rank}, prim_name);
  axis = axis < 0 ? axis + x_rank : axis;
  std::vector<int64_t> out_shape;
  for (size_t i = 0; i < x_shape.size(); ++i) {
    if (SizeToLong(i) != axis) {
      (void)out_shape.emplace_back(x_shape[i]);
    }
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr ArgMinInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  TypePtr type_ptr = prim->GetAttr(kOutputType)->cast<TensorTypePtr>()->element();
  return type_ptr;
}
}  // namespace

void ArgMin::Init(const int64_t axis, const TypeId output_type) {
  set_axis(axis);
  set_output_type(output_type);
}

void ArgMin::set_axis(const int64_t axis) { (void)this->AddAttr(kAxis, MakeValue(axis)); }
void ArgMin::set_output_type(const TypeId output_type) { (void)this->AddAttr(kOutputType, TypeIdToType(output_type)); }

int64_t ArgMin::get_axis() const { return GetValue<int64_t>(GetAttr(kAxis)); }

TypeId ArgMin::get_output_type() const {
  auto type_ptr = GetAttr(kOutputType)->cast<TensorTypePtr>()->element();
  return type_ptr->type_id();
}

AbstractBasePtr ArgMinInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  // MS_EXCEPTION_IF_NULL(primitive);
  // auto prim_name = primitive->name();
  // (void)CheckAndConvertUtils::CheckInteger("arg_min_infer", SizeToLong(input_args.size()), kEqual, 1, prim_name);

  // // Infer shape
  // auto axis = GetValue<int64_t>(primitive->GetAttr(kAxis));
  // MS_EXCEPTION_IF_NULL(input_args[0]);
  // auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  // auto x_rank = SizeToLong(x_shape.size());
  // CheckAndConvertUtils::CheckInRange<int64_t>("axis", axis, kIncludeLeft, {-x_rank, x_rank}, prim_name);
  // if (axis < 0) {
  //   axis += x_rank;
  // }
  // std::vector<int64_t> out_shape;
  // for (int64_t i = 0; i < x_rank; i++) {
  //   if (i != axis) {
  //     out_shape.push_back(x_shape[LongToSize(i)]);
  //   }
  // }

  // // Infer type
  // auto x_dtype = input_args[0]->BuildType()->cast<TensorTypePtr>()->element();
  // return std::make_shared<abstract::AbstractTensor>(x_dtype, std::make_shared<abstract::Shape>(out_shape));

  return abstract::MakeAbstract(ArgMinInferShape(primitive, input_args), ArgMinInferType(primitive, input_args));

}
REGISTER_PRIMITIVE_EVAL_IMPL(ArgMin, prim::kPrimArgMin, ArgMinInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
