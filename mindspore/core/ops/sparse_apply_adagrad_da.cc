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
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto var_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto grad_accum_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto grad_square_accum_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  auto grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[4]->BuildShape())[kShape];
  auto lr_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[5]->GetShapeTrack())[kShape];
  auto l1_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[6]->GetShapeTrack())[kShape];
  auto l2_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[7]->GetShapeTrack())[kShape];
  auto global_step_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[8]->GetShapeTrack())[kShape];

  auto scalar_shape = 0;
  (void)CheckAndConvertUtils::CheckInteger("lr_shape size", lr_shape.size(), kEqual, scalar_shape, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("l1_shape size", l1_shape.size(), kEqual, scalar_shape, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("l2_shape size", l2_shape.size(), kEqual, scalar_shape, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("global_step_shape size", global_step_shape.size(), kEqual, scalar_shape,
                                           prim_name);

  std::map<std::string, ShapeVector> same_shape_args_map;
  same_shape_args_map.insert({"shape of grad accum", grad_accum_shape});
  same_shape_args_map.insert({"shape of grad square accum", grad_square_accum_shape});
  same_shape_args_map.insert({"shape of grad", grad_shape});
  for (auto &elem : same_shape_args_map) {
    CheckAndConvertUtils::Check(elem.first, elem.second, kEqual, "var shape", var_shape, prim_name);
  }
  const int64_t kDim = 1;
  (void)CheckAndConvertUtils::CheckInteger("indices dim", SizeToLong(indices_shape.size()), kEqual, kDim, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("dimension of var", SizeToLong(var_shape.size()), kGreaterEqual, kDim,
                                           prim_name);
  (void)CheckAndConvertUtils::Check("indices shape", indices_shape[0], kEqual, "the first dimension of var",
                                    var_shape[0], prim_name);
  return std::make_shared<abstract::Shape>(var_shape);
}

TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto var_type = input_args[0]->BuildType();
  auto grad_accum_type = input_args[1]->BuildType();
  auto grad_square_accum_type = input_args[2]->BuildType();
  auto grad_type = input_args[3]->BuildType();
  auto indices_type = input_args[4]->BuildType();
  auto lr_type = input_args[5]->BuildType();
  auto l1_type = input_args[6]->BuildType();
  auto l2_type = input_args[7]->BuildType();
  auto global_step_type = input_args[8]->BuildType();

  std::map<std::string, TypePtr> args;
  (void)args.insert({"var_type", var_type});
  (void)args.insert({"gradient_accumulator_type", grad_accum_type});
  (void)args.insert({"gradient_squared_accumulator_type", grad_square_accum_type});
  (void)args.insert({"grad_type", grad_type});
  (void)args.insert({"lr_type", lr_type});
  (void)args.insert({"l1_type", l1_type});
  (void)args.insert({"l2_type", l2_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, common_valid_types, prim_name);

  const std::set<TypePtr> valid_types1 = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices", indices_type, valid_types1, prim_name);

  std::map<std::string, TypePtr> args_global_step;
  (void)args_global_step.insert({"global_step_type", global_step_type});
  const std::set<TypePtr> valid_types2 = {kInt64};
  (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args_global_step, valid_types2, prim_name);
  return var_type;
}
}  // namespace

AbstractBasePtr SparseApplyAdagradDAInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int Inputs_num = 9;
  (void)CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, Inputs_num, primitive->name());
  auto infer_type = InferType(primitive, input_args);
  auto infer_shape = InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseApplyAdagradDA, prim::kPrimSparseApplyAdagradDA, SparseApplyAdagradDAInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore
