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

#include "ops/nllloss.h"

#include "ops/op_utils.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
void NLLLoss::Init(const Reduction &reduction) { set_reduction(reduction); }

void NLLLoss::set_reduction(const Reduction &reduction) {
  int64_t reduce = reduction;
  (void)AddAttr(kReduction, api::MakeValue(reduce));
}

Reduction NLLLoss::get_reduction() const {
  auto value_ptr = GetAttr(kReduction);
  return Reduction(GetValue<int64_t>(value_ptr));
}

abstract::TupleShapePtr NLLLossInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto x_shape_ptr = input_args[0]->BuildShape();
  auto t_shape_ptr = input_args[1]->BuildShape();
  auto w_shape_ptr = input_args[2]->BuildShape();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x_shape_ptr)[kShape];
  auto t_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(t_shape_ptr)[kShape];
  auto w_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(w_shape_ptr)[kShape];
  (void)CheckAndConvertUtils::CheckInteger("logits_shape size", x_shape.size(), kGreaterEqual, 1, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("logits_shape size", x_shape.size(), kLessEqual, 2, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("labels_shape size", t_shape.size(), kEqual, 1, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("weight_shape size", w_shape.size(), kEqual, 1, primitive->name());

  ShapeVector out_shape;
  auto rshape = std::make_shared<abstract::Shape>(out_shape);
  auto reduction = Reduction(GetValue<int64_t>(primitive->GetAttr(kReduction)));
  if (reduction == Reduction::NONE) {
    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>({t_shape_ptr, rshape}));
  }
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>({rshape, rshape}));
}

TuplePtr NLLLossInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto x_type = input_args[0]->BuildType();
  auto w_type = input_args[2]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, primitive->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("w", w_type, valid_types, primitive->name());
  return std::make_shared<Tuple>(std::vector<TypePtr>{x_type, w_type});
}

MIND_API_OPERATOR_IMPL(NLLLoss, BaseOperator);
AbstractBasePtr NLLLossInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  auto infer_type = NLLLossInferType(primitive, input_args);
  auto infer_shape = NLLLossInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(NLLLoss, prim::kPrimNLLLoss, NLLLossInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
