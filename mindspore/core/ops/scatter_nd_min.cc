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

#include "ops/scatter_nd_min.h"

#include <set>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ScatterNdMinInferShape(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto var_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto updates_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  const int64_t var_rank = var_shape.size();
  const int64_t min_indices_rank = 2;
  const int64_t indices_rank = indices_shape.size();
  const int64_t updates_rank = updates_shape.size();
  const int64_t last_item_of_indices_shape = indices_shape.at(indices_rank - 1);
  (void)CheckAndConvertUtils::CheckInteger("Indices_rank", indices_rank, kGreaterEqual, min_indices_rank,
                                           "ScatterNdmin");
  (void)CheckAndConvertUtils::CheckInteger("Last_item_of_indices_shape", last_item_of_indices_shape, kLessEqual,
                                           var_rank, "ScatterNdMin");
  (void)CheckAndConvertUtils::CheckInteger("Updates_rank", updates_rank, kEqual,
                                           indices_rank - 1 + var_rank - last_item_of_indices_shape, "ScatterNdMin");
  (void)CheckAndConvertUtils::CheckInteger("Length of updates", updates_shape[0], kEqual, indices_shape[0],
                                           "ScatterNdMin");
  return std::make_shared<abstract::Shape>(var_shape);
}
TypePtr ScatterNdMinInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const std::set<TypePtr> var_valid_types = {kUInt8, kInt8, kInt32, kFloat16, kFloat32};
  const std::set<TypePtr> indices_valid_types = {kInt32};
  const std::set<TypePtr> update_valid_types = {kUInt8, kInt8, kInt32, kFloat16, kFloat32};
  auto var_type = input_args[kInputIndex0]->BuildType();
  auto indices_type = input_args[kInputIndex1]->BuildType();
  auto update_type = input_args[kInputIndex2]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("Var type", var_type, var_valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("Indices type", indices_type, indices_valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("Update type", update_type, update_valid_types, prim->name());
  return var_type;
}
}  // namespace
AbstractBasePtr ScatterNdMinInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const int64_t kInputsNum = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_type = ScatterNdMinInferType(primitive, input_args);
  auto infer_shape = ScatterNdMinInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ScatterNdMin, prim::kPrimScatterNdMin, ScatterNdMinInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
