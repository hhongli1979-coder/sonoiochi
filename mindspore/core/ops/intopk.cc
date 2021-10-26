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
#include "ops/intopk.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
void InTopK::Init(const int64_t k) { this->set_k(k); }
void InTopK::set_k(const int64_t k) { (void)this->AddAttr(kN, MakeValue(k)); }

int64_t InTopK::get_k() const {
  auto value_ptr = this->GetAttr(kN);
  return GetValue<int64_t>(value_ptr);
}
// AbstractBasePtr TopKInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
//                          const std::vector<AbstractBasePtr> &input_args) {
//  MS_EXCEPTION_IF_NULL(primitive);
//  auto prim_name = primitive->name();
//  const int64_t input_num = 2;
//  (void)CheckAndConvertUtils::CheckInteger("top_k_infer", SizeToLong(input_args.size()), kEqual, input_num,
//  prim_name);
//
//  // Infer dtype
//  for (const auto &item : input_args) {
//    MS_EXCEPTION_IF_NULL(item);
//  }
//  auto output1_type = kInt32;
//  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
//  auto output0_type =
//    CheckAndConvertUtils::CheckTensorTypeValid("input_x", input_args[0]->BuildType(), valid_types, prim_name);
//
//  // Infer shape
//  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
//  auto k_v = GetValue<int>(input_args[1]->BuildValue());
//  auto ndims = x_shape.size() - 1;
//  x_shape[ndims] = k_v;
//
//  auto output0 = std::make_shared<abstract::AbstractTensor>(output0_type, x_shape);
//  auto output1 = std::make_shared<abstract::AbstractTensor>(output1_type, x_shape);
//  AbstractBasePtrList output = {output0, output1};
//  return std::make_shared<abstract::AbstractTuple>(output);
//}

namespace {
abstract::ShapePtr InTopKInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  //  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kGreaterEqual, 1,
  //  prim_name); (void)CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);

  auto x1 = input_args[0]->BuildShape();
  auto x2 = input_args[1]->BuildShape();
  auto x1_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x1)[kShape];
  auto x2_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x2)[kShape];
  const int64_t x1_rank = 2;
  const int64_t x2_rank = 1;
  (void)CheckAndConvertUtils::CheckInteger("x1 shape", SizeToLong(x1_shape.size()), kEqual, x1_rank, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("x2 shape", SizeToLong(x2_shape.size()), kEqual, x2_rank, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("x2 shape and x1 shape", x2_shape[0], kEqual, x1_shape[0], prim_name);

  if (x1_shape[0] != x2_shape[0]) {
    MS_LOG(EXCEPTION) << "For " << prim_name << ", channel of input_x1[0] and input_x2 must be matched, "
                      << "while channel of input_x1[0] is " << x1_shape[0] << ", input_x2 is " << x2_shape[0];
  }

  //  auto x = input_args[1]->BuildShape();
  MS_EXCEPTION_IF_NULL(x2);
  auto shape_element = x2->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(shape_element);
  return shape_element;
}
TypePtr InTopKInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 2, prim_name);
  MS_EXCEPTION_IF_NULL(input_args[0]);

  const std::set<TypePtr> valid_types1 = {kFloat16, kFloat32};
  const std::set<TypePtr> valid_types2 = {kInt32};
  auto x_type1 = input_args[0]->BuildType();
  auto x_type2 = input_args[1]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x1", x_type1, valid_types1, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x2", x_type2, valid_types2, prim_name);

  //  AbstractBasePtrList x_type = {x_type1, x_type2};
  return kBool;
}
}  // namespace

AbstractBasePtr InTopKInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  auto type = InTopKInferType(primitive, input_args);
  auto shape = InTopKInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_C(kNameInTopK, InTopK);
//REGISTER_PRIMITIVE_EVAL_IMPL(InTopK, prim::kPrimInTopK, InTopKInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore
