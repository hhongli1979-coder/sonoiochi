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
#include <algorithm>

#include "ops/sparse_segment_sqrt_n.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kIndexNum0 = 0;
constexpr size_t kIndexNum1 = 1;
constexpr size_t kIndexNum2 = 2;
constexpr size_t kIndexNum3 = 3;

abstract::ShapePtr SparseSegmentSqrtNInferShape(const PrimitivePtr &prim,
                                                const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  auto max_length_ptr = prim->GetAttr("max_length");
  MS_EXCEPTION_IF_NULL(max_length_ptr);
  int64_t max_length = GetValue<int64_t>(max_length_ptr);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndexNum0]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndexNum1]->BuildShape())[kShape];
  auto segment_ids_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndexNum2]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("indices_shape", indices_shape.size(), kEqual, kIndexNum1, prim->name());
  (void)CheckAndConvertUtils::CheckInteger("segment_ids_shape", segment_ids_shape.size(), kEqual, kIndexNum1,
                                           prim->name());
  if (x_shape.size() < kIndexNum1) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', x's rank less than 1.";
  }
  if (indices_shape[kIndexNum0] != segment_ids_shape[kIndexNum0]) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', ranks of indices and segment_ids mismatch";
  }
  if (indices_shape[kIndexNum0] > x_shape[kIndexNum0]) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', indices out of range.";
  }
  if (segment_ids_shape[kIndexNum0] > x_shape[kIndexNum0]) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', segment_ids out of range.";
  }
  if (input_args[kIndexNum2]->isa<abstract::AbstractTensor>() &&
      !input_args[kIndexNum2]->BuildValue()->isa<AnyValue>() && !input_args[kIndexNum2]->BuildValue()->isa<None>()) {
    auto segment_ids_value = input_args[kIndexNum2]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(segment_ids_value);
    auto segment_ids_value_ptr = segment_ids_value->BuildValue();
    MS_EXCEPTION_IF_NULL(segment_ids_value_ptr);
    auto segment_ids_value_ptr_tensor =
      CheckAndConvertUtils::CheckTensorIntValue("segment_ids_value_ptr", segment_ids_value_ptr, prim->name());
    auto segment_ids_last_value = static_cast<size_t>(segment_ids_value_ptr_tensor.back()) + kIndexNum1;
    ShapeVector y_shape = x_shape;
    if (segment_ids_last_value < kIndexNum1) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "', segment_ids must >= 0!";
    } else {
      y_shape[kIndexNum0] = segment_ids_last_value;
      return std::make_shared<abstract::Shape>(y_shape);
    }
  } else {
    ShapeVector y_shape = {abstract::Shape::SHP_ANY};
    ShapeVector infer_shape_min = {kIndexNum0};
    ShapeVector infer_shape_max = {max_length};
    return std::make_shared<abstract::Shape>(y_shape, infer_shape_min, infer_shape_max);
  }
}

TypePtr SparseSegmentSqrtNInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto x_type = input_args[kIndexNum0]->BuildType();
  auto indices_type = input_args[kIndexNum1]->BuildType();
  auto segment_ids_type = input_args[kIndexNum2]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> common_valid_types = {kInt32, kInt64};
  std::map<std::string, TypePtr> types;
  CheckAndConvertUtils::CheckTensorTypeValid("input", x_type, valid_types, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("indices", indices_type, common_valid_types, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("segment_ids", segment_ids_type, common_valid_types, prim->name());
  return input_args[kIndexNum0]->BuildType();
}
}  // namespace

MIND_API_BASE_IMPL(SparseSegmentSqrtN, PrimitiveC, BaseOperator);
AbstractBasePtr SparseSegmentSqrtNInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &prim,
                                        const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const int64_t input_num = kIndexNum3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, prim_name);
  auto types = SparseSegmentSqrtNInferType(prim, input_args);
  auto shapes = SparseSegmentSqrtNInferShape(prim, input_args);
  return abstract::MakeAbstract(shapes, types);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseSegmentSqrtN, prim::kPrimSparseSegmentSqrtN, SparseSegmentSqrtNInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
