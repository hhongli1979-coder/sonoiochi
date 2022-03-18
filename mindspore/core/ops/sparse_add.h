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

#include <set>
#include <map>
#include <string>
#include <vector>
#include <memory>

#include "ops/sparse_add.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
const size_t kone = 1;
const size_t ktwo = 2;

TuplePtr SparseAddInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto x1_indices_type = input_args[0]->BuildType();
  auto x1_values_type = input_args[1]->BuildType();
  auto x1_shape_type = input_args[2]->BuildType();
  auto x2_indices_type = input_args[3]->BuildType();
  auto x2_values_type = input_args[4]->BuildType();
  auto x2_shape_type = input_args[5]->BuildType();
  auto thresh_type = input_args[6]->BuildType();
  const std::set<TypePtr> common_valid_types = {kFloat32, kInt8,    kInt16,     kInt32,
                                                kInt64,   kFloat64, kComplex64, kComplex128};
  const std::set<TypePtr> valid_types = {kFloat32, kInt8, kInt16, kInt32, kInt64, kFloat64};
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x1_values", x1_values_type);
  (void)types.emplace("x2_values", x2_values_type);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x1_indices", x1_indices_type, {kInt64}, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x1_shape", x1_shape_type, {kInt64}, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x2_indices", x2_indices_type, {kInt64}, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x2_shape", x2_shape_type, {kInt64}, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, common_valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("thresh", thresh_type, valid_types, prim->name());
  std::vector<TypePtr> types_list = {input_args[0]->BuildType(), input_args[1]->BuildType(),
                                     input_args[2]->BuildType()};
  return std::make_shared<Tuple>(types_list);
}

abstract::TupleShapePtr SparseAddInferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x1_indices_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto x1_values_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto x1_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto x2_indices_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  auto x2_values_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex4]->BuildShape())[kShape];
  auto x2_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex5]->BuildShape())[kShape];
  auto thresh_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex6]->BuildShape())[kShape];
  if (x1_indices_shape.size() != ktwo || x1_values_shape.size() != kone || x1_shape_shape.size() != kone) {
    MS_EXCEPTION(ValueError) << "For SparseAdd, input x1_indices should be a 2-D tensor"
                             << ", input x1_values should be a 1-D tensor"
                             << ", input x1_shape should be a 1-D tensor"
                             << ", while dim0 = " << x1_indices_shape.size() << ", dim1 = " << x1_values_shape.size()
                             << ", dim2 = " << x1_shape_shape.size();
  }
  if (x1_indices_shape[0] != x1_values_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", first dimsize of `x1_indices` and first dimsize of `x1_values` should be the same"
                             << ", while x1_indices_shape[0] is " << x1_indices_shape[0] << ", x1_values_shape[0] is "
                             << x1_values_shape[0];
  }
  if (x1_indices_shape[1] != x1_shape_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", second dimsize of `x1_indices` and first dimsize of `x1_shape` should be the same"
                             << ", while x1_indices_shape[1] is " << x1_indices_shape[1] << ", x1_shape_shape[0] is "
                             << x1_shape_shape[0];
  }
  if (x2_indices_shape.size() != ktwo || x2_values_shape.size() != kone || x2_shape_shape.size() != kone) {
    MS_EXCEPTION(ValueError) << "For SparseAdd, input x2_indices should be a 2-D tensor"
                             << ", input x2_values should be a 1-D tensor"
                             << ", input x2_shape should be a 1-D tensor"
                             << ", while dim0 = " << x2_indices_shape.size() << ", dim1 = " << x2_values_shape.size()
                             << ", dim2 = " << x2_shape_shape.size();
  }
  if (x2_indices_shape[0] != x2_values_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", first dimsize of `x2_indices` and first dimsize of `x2_values` should be the same"
                             << ", while x2_indices_shape[0] is " << x2_indices_shape[0] << ", x2_values_shape[0] is "
                             << x2_values_shape[0];
  }
  if (x2_indices_shape[1] != x2_shape_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", second dimsize of `x2_indices` and first dimsize of `x2_shape` should be the same"
                             << ", while x2_indices_shape[1] is " << x2_indices_shape[1] << ", x2_shape_shape[0] is "
                             << x2_shape_shape[0];
  }
  if (x1_shape_shape[0] != x2_shape_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", shape of `x1_shape` and shape of `x2_shape` should be the same"
                             << ", while x1_shape_shape[0] is " << x1_shape_shape[0] << ", x2_shape_shape[0] is "
                             << x2_shape_shape[0];
  }
  if (thresh_shape.size() != 0) {
    MS_EXCEPTION(ValueError) << "For SparseAdd, input thresh should be a 0-D tensor"
                             << ", but dim = " << thresh_shape.size();
  }
  ShapeVector sum_indices_shape = {-1, x1_shape_shape[0]};
  ShapeVector sum_indices_min_shape = {0, x1_shape_shape[0]};
  ShapeVector sum_indices_max_shape = {x1_indices_shape[0] + x2_indices_shape[0], x1_shape_shape[0]};
  ShapeVector sum_values_shape = {-1};
  ShapeVector sum_values_min_shape = {0};
  ShapeVector sum_values_max_shape = {x1_indices_shape[0] + x2_indices_shape[0]};
  auto sum_shape = input_args[2]->BuildShape();
  MS_EXCEPTION_IF_NULL(sum_shape);
  abstract::ShapePtr sum_shape_shape_list = sum_shape->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(sum_shape_shape_list);
  abstract::ShapePtr sum_indices_shape_list =
    std::make_shared<abstract::Shape>(sum_indices_shape, sum_indices_min_shape, sum_indices_max_shape);
  abstract::ShapePtr sum_values_shape_list =
    std::make_shared<abstract::Shape>(sum_values_shape, sum_values_min_shape, sum_values_max_shape);
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{sum_indices_shape_list, sum_values_shape_list, sum_shape_shape_list});
}
}  // namespace

AbstractBasePtr SparseAddInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 7;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = SparseAddInferType(primitive, input_args);
  auto infer_shape = SparseAddInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseAdd, prim::kPrimSparseAdd, SparseAddInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
