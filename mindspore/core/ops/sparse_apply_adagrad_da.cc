/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "ops/sparse_apply_adagrad_da.h"

#include <algorithm>
#include <set>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr SparseApplyAdagradDAInferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) {
  auto var_shape_ptr = input_args[kInputIndex0]->BuildShape();
  auto grad_accum_shape_ptr = input_args[kInputIndex1]->BuildShape();
  auto grad_square_accum_shape_ptr = input_args[kInputIndex2]->BuildShape();
  auto var_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(var_shape_ptr)[kShape];
  auto lr_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  auto l1_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex4]->BuildShape())[kShape];
  auto l2_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex5]->BuildShape())[kShape];
  auto global_step_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex6]->BuildShape())[kShape];
  auto grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex7]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex8]->BuildShape())[kShape];
  if (*grad_accum_shape_ptr != *var_shape_ptr) {
    MS_EXCEPTION(ValueError) << primitive->name() << " evaluator arg grad_accum shape "
                             << grad_accum_shape_ptr->ToString() << " are not consistent with var shape "
                             << var_shape_ptr->ToString();
  }
  if (*grad_square_accum_shape_ptr != *var_shape_ptr) {
    MS_EXCEPTION(ValueError) << primitive->name() << " evaluator arg grad_square_accum shape "
                             << grad_square_accum_shape_ptr->ToString() << " are not consistent with var shape "
                             << var_shape_ptr->ToString();
  }
  auto var_shape_size = var_shape.size();
  auto grad_shape_size = grad_shape.size();
  auto indices_shape_size = indices_shape.size();
  if (var_shape_size != grad_shape_size) {
    MS_EXCEPTION(ValueError) << primitive->name()
                             << " grad's shape must be the same as var's shape except first dimension, var's shape is "
                             << var_shape << " but grad is " << grad_shape;
  }
  for (size_t i = 1; i < var_shape_size; i++) {
    if (var_shape[i] != grad_shape[i]) {
      MS_EXCEPTION(ValueError)
        << primitive->name() << " grad's shape must be the same as var's shape except first dimension, var's shape is "
        << var_shape << " but grad is " << grad_shape;
    }
  }
  const int64_t kShapeSize0 = 0;
  (void)CheckAndConvertUtils::CheckInteger("lr_shape size", lr_shape.size(), kEqual, kShapeSize0, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("l1_shape size", l1_shape.size(), kEqual, kShapeSize0, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("l2_shape size", l2_shape.size(), kEqual, kShapeSize0, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("global_step_shape size", global_step_shape.size(), kEqual, kShapeSize0,
                                           primitive->name());
  const int64_t kShapeSize1 = 1;
  // Indices must be rank 1
  (void)CheckAndConvertUtils::CheckInteger("indices_shape size", indices_shape_size, kEqual, kShapeSize1,
                                           primitive->name());
  // Grad dimension must be equal or greater than 1
  (void)CheckAndConvertUtils::CheckInteger("grad_shape size", grad_shape.size(), kGreaterEqual, kShapeSize1,
                                           primitive->name());
  if (indices_shape[0] != grad_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name()
                             << " the indices size must equal to grad first dimension size " << grad_shape[0]
                             << ", but got " << indices_shape[0];
  }
  auto var = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->GetShapeTrack())[kShape];
  return std::make_shared<abstract::Shape>(var);
}

TypePtr SparseApplyAdagradDAInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto var_dtype = input_args[kInputIndex0]->BuildType();
  auto grad_accum_dtype = input_args[kInputIndex1]->BuildType();
  auto grad_square_accum_dtype = input_args[kInputIndex2]->BuildType();
  auto lr_dtype = input_args[kInputIndex3]->BuildType();
  auto l1_dtype = input_args[kInputIndex4]->BuildType();
  auto l2_dtype = input_args[kInputIndex5]->BuildType();
  auto global_step_dtype = input_args[kInputIndex6]->BuildType();
  auto grad_dtype = input_args[kInputIndex7]->BuildType();
  auto indices_dtype = input_args[kInputIndex8]->BuildType();

  const std::set<TypePtr> valid_types = {kFloat32, kFloat16};
  std::map<std::string, TypePtr> args_var;
  (void)args_var.insert({"var_dtype", var_dtype});
  (void)args_var.insert({"grad_accum_dtype", grad_accum_dtype});
  (void)args_var.insert({"grad_square_accum_dtype", grad_square_accum_dtype});
  (void)args_var.insert({"grad_dtype", grad_dtype});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args_var, valid_types, primitive->name());

  std::map<std::string, TypePtr> args_lr;
  (void)args_lr.insert({"lr_dtype", lr_dtype});
  (void)args_lr.insert({"l1_dtype", l1_dtype});
  (void)args_lr.insert({"l2_dtype", l2_dtype});
  (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args_lr, valid_types, primitive->name());

  std::map<std::string, TypePtr> args_global_step;
  const std::set<TypePtr> valid_types1 = {kInt32};
  (void)args_global_step.insert({"global_step_dtype", global_step_dtype});
  (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args_global_step, valid_types1, primitive->name());

  std::map<std::string, TypePtr> args_indices;
  const std::set<TypePtr> valid_types2 = {kInt32, kInt64};
  (void)args_indices.insert({"indices_dtype", indices_dtype});
  (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args_indices, valid_types2, primitive->name());

  return CheckAndConvertUtils::CheckTensorTypeValid("var", var_dtype, valid_types, primitive->name());
}
}  // namespace

AbstractBasePtr SparseApplyAdagradDAInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 9;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, kInputNum,
                                           primitive->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = SparseApplyAdagradDAInferType(primitive, input_args);
  auto infer_shape = SparseApplyAdagradDAInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(SparseApplyAdagradDA, prim::kPrimSparseApplyAdagradDA, SparseApplyAdagradDAInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore
