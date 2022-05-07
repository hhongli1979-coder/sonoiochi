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

#include "ops/sparse_segment_sqrt_n_with_num_segments.h"
#include "abstract/dshape.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kIndex0 = 0;
constexpr int64_t kIndex1 = 1;
constexpr int64_t kIndex2 = 2;
constexpr int64_t kIndex3 = 3;
constexpr int64_t kIndex4 = 4;

abstract::ShapePtr SparseSegmentSqrtNWithNumSegmentsInferShape(const PrimitivePtr &prim,
                                                               const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  auto max_length_ptr = prim->GetAttr("max_length");
  MS_EXCEPTION_IF_NULL(max_length_ptr);
  int64_t max_length = GetValue<int64_t>(max_length_ptr);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndex0]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndex1]->BuildShape())[kShape];
  auto segment_ids_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndex2]->BuildShape())[kShape];
  auto num_segments_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndex3]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("indices_shape", indices_shape.size(), kEqual, kIndex1, prim->name());
  (void)CheckAndConvertUtils::CheckInteger("segment_ids_shape", segment_ids_shape.size(), kEqual, kIndex1,
                                           prim->name());
  if (x_shape.size() < kIndex1) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", rank of x cannot less than 1.";
  }
  if (indices_shape[kIndex0] != segment_ids_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", rank of indices and segment_ids mismatch";
  }
  if (indices_shape[kIndex0] > x_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", indices out of range.";
  }
  if (segment_ids_shape[kIndex0] > x_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", segment_ids out of range.";
  }
  if (num_segments_shape.size() > kIndex1) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", num_segments should be at most 1-D.";
  }
  if (num_segments_shape.size() == kIndex1) {
    if (num_segments_shape[kIndex0] != kIndex1) {
      MS_EXCEPTION(ValueError) << "For " << prim_name << ", the numelement of num_segments should be 1.";
    }
  }
  if (input_args[kIndex3]->isa<abstract::AbstractTensor>() && !input_args[kIndex3]->BuildValue()->isa<AnyValue>() &&
      !input_args[kIndex3]->BuildValue()->isa<None>()) {
    auto num_segments_value = input_args[kIndex3]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(num_segments_value);
    auto num_segments_value_ptr = num_segments_value->BuildValue();
    MS_EXCEPTION_IF_NULL(num_segments_value_ptr);
    auto num_segments_value_ptr_tensor =
      CheckAndConvertUtils::CheckTensorIntValue("num_segments_value_ptr", num_segments_value_ptr, prim->name());
    auto dim_zero = num_segments_value_ptr_tensor.back();
    if (dim_zero < kIndex1) {
      MS_EXCEPTION(ValueError) << "For " << prim_name
                               << ", num_segments must bigger than the last number of segment_ids.";
    } else {
      auto num_elements = dim_zero;
      for (size_t i = 0; i < x_shape.size(); i++) {
        num_elements *= x_shape[i];
      }
      if (num_elements > max_length) {
        MS_EXCEPTION(ValueError) << "For " << prim_name
                                 << ", the number of elements of output must be less than max length: " << max_length
                                 << ", but got " << num_elements
                                 << "! The shape of output should be reduced or max_length should be increased.";
      }
      ShapeVector y_shape = x_shape;
      y_shape[kIndex0] = dim_zero;
      return std::make_shared<abstract::Shape>(y_shape);
    }
  } else {
    const uint32_t input_shapes = static_cast<uint32_t>(std::pow(max_length, 1.0 / x_shape.size()));
    std::vector<int64_t> output_shape;
    ShapeVector shape_min;
    ShapeVector shape_max;
    for (size_t i = 0; i < x_shape.size(); i++) {
      output_shape.push_back(abstract::Shape::SHP_ANY);
      shape_min.push_back(kIndex0);
      shape_max.push_back(input_shapes);
    }
    return std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
  }
}

TypePtr SparseSegmentSqrtNWithNumSegmentsInferType(const PrimitivePtr &prim,
                                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto x_type = input_args[kIndex0]->BuildType();
  auto indices_type = input_args[kIndex1]->BuildType();
  auto segment_ids_type = input_args[kIndex2]->BuildType();
  auto num_segments_type = input_args[kIndex3]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  std::map<std::string, TypePtr> types;
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim->name());
  (void)types.emplace("indices", indices_type);
  (void)types.emplace("segment_ids", segment_ids_type);
  (void)types.emplace("num_segments", num_segments_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kInt32, kInt64}, prim->name());
  return input_args[kInputIndex0]->BuildType();
}
}  // namespace

MIND_API_OPERATOR_IMPL(SparseSegmentSqrtNWithNumSegments, BaseOperator);
AbstractBasePtr SparseSegmentSqrtNWithNumSegmentsInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &prim,
                                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const int64_t input_num = kIndex4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, prim_name);
  auto types = SparseSegmentSqrtNWithNumSegmentsInferType(prim, input_args);
  auto shapes = SparseSegmentSqrtNWithNumSegmentsInferShape(prim, input_args);
  return abstract::MakeAbstract(shapes, types);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseSegmentSqrtNWithNumSegments, prim::kPrimSparseSegmentSqrtNWithNumSegments,
                             SparseSegmentSqrtNWithNumSegmentsInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
