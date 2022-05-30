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

#include "ops/grad/nllloss_grad.h"

#include "ops/op_utils.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
void NLLLossGrad::Init(const Reduction &reduction) { set_reduction(reduction); }

void NLLLossGrad::set_reduction(const Reduction &reduction) {
  int64_t reduce = reduction;
  (void)AddAttr(kReduction, api::MakeValue(reduce));
}

Reduction NLLLossGrad::get_reduction() const {
  auto value_ptr = GetAttr(kReduction);
  return Reduction(GetValue<int64_t>(value_ptr));
}

abstract::ShapePtr NLLLossGradInferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 5;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto x_shape_ptr = input_args[0]->BuildShape();
  auto t_shape_ptr = input_args[2]->BuildShape();
  auto w_shape_ptr = input_args[3]->BuildShape();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x_shape_ptr)[kShape];
  auto t_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(t_shape_ptr)[kShape];
  auto w_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(w_shape_ptr)[kShape];
  (void)CheckAndConvertUtils::CheckInteger("logits_shape size", x_shape.size(), kGreaterEqual, 1, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("logits_shape size", x_shape.size(), kLessEqual, 2, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("labels_shape size", t_shape.size(), kEqual, 1, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("weight_shape size", w_shape.size(), kEqual, 1, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("logits_shape[0]", x_shape[0], kEqual, t_shape[0], primitive->name());

  auto x_shape_output = x_shape_ptr->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(x_shape_output);
  return x_shape_output;
}

TypePtr NLLLossGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 5;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto orig_input_type = input_args[0]->BuildType();
  return orig_input_type;
}

AbstractBasePtr NLLLossGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) {
  auto type = NLLLossGradInferType(primitive, input_args);
  auto shape = NLLLossGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}

MIND_API_OPERATOR_IMPL(NLLLossGrad, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(NLLLossGrad, prim::kPrimNLLLossGrad, NLLLossGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
