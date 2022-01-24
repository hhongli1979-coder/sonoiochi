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

#include "ops/scatter_nd_max.h"

#include <map>
#include <set>
#include <string>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ScatterNdMaxInferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto input_x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto updates_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("input_x rank", input_x_shape.size(), kGreaterEqual, 1);
  const int64_t kRank2 = 2;
  (void)CheckAndConvertUtils::CheckInteger("indices rank", indices_shape.size(), kGreaterEqual, kRank2);
  auto last_dim = indices_shape.back();
  (void)CheckAndConvertUtils::CheckInteger("indices_shape[-1]", last_dim, kLessEqual, input_x_shape.size());
  indices_shape.pop_back();
  (void)indices_shape.insert(indices_shape.end(), input_x_shape.begin() + last_dim, input_x_shape.end());
  CheckAndConvertUtils::Check("updates_shape", updates_shape, kEqual,
                              "indices_shape[:-1] + input_x_shape[indices_shape[-1]:]", indices_shape, prim_name);
  auto output_shape = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
  return output_shape;
}

TypePtr ScatterNdMaxInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto indices_type_ptr = input_args[kInputIndex1]->BuildType();
  const std::set<TypePtr> indices_type = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices type", indices_type_ptr, indices_type, prim_name);
  std::map<std::string, TypePtr> type_dict;
  (void)type_dict.emplace("input_x", input_args[kInputIndex0]->BuildType());
  (void)type_dict.emplace("updates", input_args[kInputIndex2]->BuildType());
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kInt32, kInt8, kUInt8};
  return CheckAndConvertUtils::CheckTensorTypeSame(type_dict, valid_types, prim_name);
}
}  // namespace

AbstractBasePtr ScatterNdMaxInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, input_num, primitive->name());
  auto infer_type = ScatterNdMaxInferType(primitive, input_args);
  auto infer_shape = ScatterNdMaxInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ScatterNdMax, prim::kPrimScatterNdMax, ScatterNdMaxInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
