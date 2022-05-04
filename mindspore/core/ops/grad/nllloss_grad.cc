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

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr NLLLossGradInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto logits_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto labels_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto weight_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  auto logits_rank = logits_shape.size();
  // check rank
  if((logits_rank != 1) && (logits_rank != 2)) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', input 'logits' must be 1D or 2D. But got shape: "
                             << input_args[kInputIndex0]->BuildShape()->ToString() << ".";
  }
  (void)CheckAndConvertUtils::CheckInteger("labels's rank'", labels_shape.size(), kEqual, 1, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("weight's rank'", weight_shape.size(), kEqual, 1, prim_name);
  auto logits_shape_ptr = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
  auto labels_shape_ptr = input_args[kInputIndex2]->BuildShape()->cast<abstract::ShapePtr>();
  auto weight_shape_ptr = input_args[kInputIndex3]->BuildShape()->cast<abstract::ShapePtr>();
  // check shape
  if (!logits_shape_ptr->IsDynamic() && !labels_shape_ptr->IsDynamic()) {
    if(logits_shape[0] != labels_shape[0]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "', logits_shape[0] must be equal to labels_shape[0]. But got logits_shape[0]: "
                               << logits_shape[0] << ", labels_shape[0]: " << labels_shape[0] << ".";
    }
  }
  if (!logits_shape_ptr->IsDynamic() && !weight_shape_ptr->IsDynamic()) {
    if (logits_rank == 1) {
      if (logits_shape[0] != weight_shape[0]) {
        MS_EXCEPTION(ValueError) << "For '" << prim_name
                                 << "', logits_shape[0] must be equal to weight_shape[0]. But got logits_shape[0]: "
                                 << logits_shape[0] << ", weight_shape[0]: " << weight_shape[0] << ".";
      }
    } else {
      if (logits_shape[1] != weight_shape[0]) {
        MS_EXCEPTION(ValueError) << "For '" << prim_name
                                 << "', logits_shape[1] must be equal to weight_shape[0]. But got logits_shape[1]: "
                                 << logits_shape[1] << ", weight_shape[0]: " << weight_shape[0] << ".";
      }
    }
  }
  return logits_shape_ptr;
}

TypePtr NLLLossGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto logits_type = input_args[kInputIndex0]->BuildType();
  auto loss_grad_type = input_args[kInputIndex1]->BuildType();
  auto labels_type = input_args[kInputIndex2]->BuildType();
  auto weight_type = input_args[kInputIndex3]->BuildType();
  auto total_weight_type = input_args[kInputIndex4]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  const std::set<TypePtr> labels_valid_types = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("logits_dtype", logits_type, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("loss_grad_dtype", loss_grad_type, valid_types,prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("labels_dtype", labels_type, labels_valid_types, prim_name);
  std::map<std::string, TypePtr> args;
  (void)args.insert({"weight_type", weight_type});
  (void)args.insert({"total_weight_dtype", total_weight_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, prim_name);
  return logits_type;
}
}

void NLLLossGrad::Init(const Reduction &reduction) { set_reduction(reduction); }

void NLLLossGrad::set_reduction(const Reduction &reduction) {
  int64_t reduce = reduction;
  (void)AddAttr(kReduction, api::MakeValue(reduce));
}

Reduction NLLLossGrad::get_reduction() const {
  auto value_ptr = GetAttr(kReduction);
  return Reduction(GetValue<int64_t>(value_ptr));
}

AbstractBasePtr NLLLossGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 5;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, kInputNum,
                                           primitive->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = NLLLossGradInferType(primitive, input_args);
  auto infer_shape = NLLLossGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

MIND_API_OPERATOR_IMPL(NLLLossGrad, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(NLLLossGrad, prim::kPrimNLLLossGrad, NLLLossGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
