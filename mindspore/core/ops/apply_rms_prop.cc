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
#include "ops/apply_rms_prop.h"

#include <algorithm>
#include <set>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ApplyRMSPropInferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto var_shape = input_args[kInputIndex0]->BuildShape();
  auto mean_square_shape = input_args[kInputIndex1]->BuildShape();
  auto moment_shape = input_args[kInputIndex2]->BuildShape();
  auto grad_shape = input_args[kInputIndex4]->BuildShape();
  auto var_shape_ptr = var_shape->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(var_shape_ptr);
  auto mean_square_shape_ptr = mean_square_shape->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(mean_square_shape_ptr);
  auto moment_shape_ptr = moment_shape->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(moment_shape_ptr);
  auto grad_shape_ptr = grad_shape->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(grad_shape_ptr);
  if (var_shape_ptr->IsDynamic() || mean_square_shape_ptr->IsDynamic() || moment_shape_ptr->IsDynamic() ||
      grad_shape_ptr->IsDynamic()) {
    return var_shape_ptr;
  }
  if (*var_shape != *mean_square_shape) {
    MS_EXCEPTION(ValueError) << prim_name << " evaluator arg mean_square shape " << mean_square_shape->ToString()
                             << " are not consistent with var shape " << var_shape->ToString();
  }
  if (*var_shape != *moment_shape) {
    MS_EXCEPTION(ValueError) << prim_name << " evaluator arg moment shape " << moment_shape->ToString()
                             << " are not consistent with var shape " << var_shape->ToString();
  }
  if (*var_shape != *grad_shape) {
    MS_EXCEPTION(ValueError) << prim_name << " evaluator arg grad shape " << grad_shape->ToString()
                             << " are not consistent with var shape " << var_shape->ToString();
  }
  return var_shape_ptr;
}
TypePtr ApplyRMSPropInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto var_type = input_args[kInputIndex0]->BuildType();
  auto mean_square_type = input_args[kInputIndex1]->BuildType();
  auto moment_type = input_args[kInputIndex2]->BuildType();
  auto lr_type = input_args[kInputIndex3]->BuildType();
  auto grad_type = input_args[kInputIndex4]->BuildType();
  auto decay_type = input_args[kInputIndex5]->BuildType();
  auto momentum_type = input_args[kInputIndex6]->BuildType();
  auto epsilon_type = input_args[kInputIndex7]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  // var, mean_square, moment, grad must have the same type
  std::map<std::string, TypePtr> args;
  (void)args.insert({"var_type", var_type});
  (void)args.insert({"mean_square_type", mean_square_type});
  (void)args.insert({"moment_type", moment_type});
  (void)args.insert({"grad_type", grad_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, {kNumber}, prim_name);
  // decay, momentum, epsilon muast have the same type
  std::map<std::string, TypePtr> args_decay;
  (void)args_decay.insert({"decay_type", decay_type});
  (void)args_decay.insert({"momentum_type", momentum_type});
  (void)args_decay.insert({"epsilon_type", epsilon_type});
  (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args_decay, valid_types, prim_name);
  // lr and decay must have the same type
  std::map<std::string, TypePtr> args_lr;
  (void)args_lr.insert({"lr_type", lr_type});
  (void)args_lr.insert({"decay_type", decay_type});
  (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args_lr, valid_types, prim_name, true);
  return var_type;
}
}  // namespace

ValuePtr ApplyRMSPropInferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto decay = input_args[kInputIndex5]->BuildValue();
  auto momentum = input_args[kInputIndex6]->BuildValue();
  auto epsilon = input_args[kInputIndex7]->BuildValue();
  if (decay == nullptr || momentum == nullptr || epsilon == nullptr) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', 'decay', 'momentum' and 'epsilon' can not be None, "
                             << "but got 'decay':" << decay->ToString() << ", 'momentum':" << momentum->ToString()
                             << "and 'epsilon':" << epsilon->ToString() << ".";
  }
  return nullptr;
}

MIND_API_OPERATOR_IMPL(ApplyRMSProp, BaseOperator);

AbstractBasePtr ApplyRMSPropInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 5;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, kInputNum,
                                           primitive->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = ApplyRMSPropInferType(primitive, input_args);
  auto infer_shape = ApplyRMSPropInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(ApplyRMSProp, prim::kPrimApplyRMSProp, ApplyRMSPropInfer, ApplyRMSPropInferValue, true);
}  // namespace ops
}  // namespace mindspore
