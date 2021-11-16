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

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "ops/grad/binary_cross_entropy_grad.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/abstract_value.h"
#include "ops/primitive_c.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr BinaryCrossEntropyGradInferShape(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto y_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto weight_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  CheckAndConvertUtils::Check("x shape", x_shape, kEqual, "y shape", y_shape, prim_name);
  if (weight_shape.size() > 0) {
    CheckAndConvertUtils::Check("y shape", y_shape, kEqual, "weight shape", weight_shape, prim_name);
  }
  auto z = input_args[0]->BuildShape();
  MS_EXCEPTION_IF_NULL(z);
  auto shape_element = z->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(shape_element);
  return shape_element;
}

TypePtr BinaryCrossEntropyGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
//  auto x_type = input_args[0]->BuildType();
//  MS_EXCEPTION_IF_NULL(x_type);
//  auto y_type = input_args[1]->BuildType();
//  MS_EXCEPTION_IF_NULL(y_type);
//  auto doutput_type = input_args[2]->BuildType();
  MS_EXCEPTION_IF_NULL(input_args[0]);
  MS_EXCEPTION_IF_NULL(input_args[1]);
  MS_EXCEPTION_IF_NULL(input_args[2]);
  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto y = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  auto doutput = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 2);

  (void)abstract::CheckDtypeSame(prim_name, x, doutput);
  (void)abstract::CheckDtypeSame(prim_name, y, doutput);
  auto x_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(x_type);
  auto y_type = input_args[1]->BuildType();
  MS_EXCEPTION_IF_NULL(y_type);
  auto doutput_type = input_args[2]->BuildType();
  MS_EXCEPTION_IF_NULL(doutput_type);
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x_type", x_type);
  (void)types.emplace("y_type", y_type);
  (void)types.emplace("doutput_type", doutput_type);
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  auto infer_type = CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());
  MS_EXCEPTION_IF_NULL(input_args[3]);
  auto weight = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 2);
//  auto weight_type = input_args[3]->BuildType();
  auto weight_type = input_args[3]->BuildType();
  MS_EXCEPTION_IF_NULL(weight_type);
  if (weight_type != nullptr) {
    infer_type = abstract::CheckDtypeSame(prim_name, x, weight);
  }
  MS_EXCEPTION_IF_NULL(infer_type);
  return infer_type;
}
}  // namespace

void BinaryCrossEntropyGrad::Init(const Reduction &reduction) { set_reduction(reduction); }

void BinaryCrossEntropyGrad::set_reduction(const Reduction &reduction) {
  int64_t swi = reduction;
  (void)this->AddAttr(kReduction, MakeValue(swi));
}

Reduction BinaryCrossEntropyGrad::get_reduction() const {
  auto value_ptr = GetAttr(kReduction);
  return Reduction(GetValue<int64_t>(value_ptr));
}

AbstractBasePtr BinaryCrossEntropyGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const int64_t input_num = 4;
  (void)CheckAndConvertUtils::CheckInteger("BinaryCrossEntropyGrad infer", SizeToLong(input_args.size()), kGreaterEqual,
                                           input_num, primitive->name());
  auto shape = BinaryCrossEntropyGradInferShape(primitive, input_args);
  auto type =  BinaryCrossEntropyGradInferType(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(BinaryCrossEntropyGrad, prim::kPrimBinaryCrossEntropyGrad, BinaryCrossEntropyGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
