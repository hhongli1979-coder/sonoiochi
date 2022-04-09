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

#include <map>
#include <set>
#include <string>
#include <algorithm>
#include <string>
#include "ops/kldivlossgrad.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"
#include "mindapi/src/helper.h"
namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr KLDivLossGradInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto input_grad_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape());
  auto input_grad_shape = input_grad_map[kShape];
  auto input_x_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape());
  auto input_x_shape = input_x_map[kShape];
  auto input_target_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape());
  auto input_target_shape = input_target_map[kShape];
  CheckAndConvertUtils::Check("grad shape", input_grad_shape, kEqual, input_x_shape, op_name, ValueError);
  CheckAndConvertUtils::Check("x shape", input_x_shape, kEqual, input_target_shape, op_name, ValueError);
//   auto reduction = GetValue<std::string>(primitive->GetAttr(kReduction));
//   std::vector<std::int64_t> output_y_shape;
//   if(reduction == "batchmean" || reduction == "mean" || reduction == "sum"){
//     output_y_shape.resize(1);
//     output_y_shape[0] = 1;
//   }else{
//     output_y_shape = input_x_shape;
//   }
  // auto x2_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape());
  // auto x2_shape = x2_shape_map[kShape];
  // auto value_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape());
  // auto value_shape = value_shape_map[kShape];
  // auto broadcast_shape = CalBroadCastShape(x1_shape, x2_shape, op_name, "x1", "x2");
  // if (input_args[kInputIndex3]->isa<abstract::AbstractTensor>()) {
  //   CalBroadCastShape(x1_shape, value_shape, op_name, "x1", "value");
  //   CalBroadCastShape(x2_shape, value_shape, op_name, "x2", "value");
  //   broadcast_shape = CalBroadCastShape(broadcast_shape, value_shape, op_name);
  // }
  // broadcast_shape = CalBroadCastShape(broadcast_shape, input_data, op_name);
  return std::make_shared<abstract::Shape>(input_x_shape);
}

TypePtr KLDivLossGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto op_name = prim->name();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  auto input_grad_type      = input_args[kInputIndex0]->BuildType();
  auto input_input_type         = input_args[kInputIndex1]->BuildType();
  auto input_target_type    = input_args[kInputIndex2]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("grad", input_grad_type, valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input", input_input_type, valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("target", input_target_type, valid_types, op_name);
  std::map<std::string, TypePtr> types;
  (void)types.emplace("grad", input_grad_type);
  (void)types.emplace("input", input_input_type);
  (void)types.emplace("target", input_target_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, op_name);
  return input_input_type;
}
}  // namespace
MIND_API_BASE_IMPL(KLDivLossGrad, PrimitiveC, BaseOperator);
AbstractBasePtr KLDivLossGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_shape = KLDivLossGradInferShape(primitive, input_args);
  auto infer_type = KLDivLossGradInferType(primitive, input_args);
  std::set<std::string> check_list{"mean", "sum", "batchmean", "none"};
  // auto reduction = GetValue<std::string>(primitive->GetAttr(kReduction));
  // CheckAndConvertUtils::CheckString(input_args, reduction, check_list, primitive->name())
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(KLDivLossGrad, prim::kPrimKLDivLossGrad, KLDivLossGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
