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
#include "ops/unsorted_segment_prod.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr UnsortedSegmentProdInferShape(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto input_x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto x_shape = input_x_shape_map[kShape];
  ShapeVector output_shape = {};
  auto segment_ids_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("input_x size", SizeToLong(x_shape.size()), kGreaterThan, 0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("segment_ids size", SizeToLong(segment_ids_shape.size()), kEqual, 1,
                                           prim_name);
  CheckAndConvertUtils::Check("input_x size", int64_t(x_shape.size()), kGreaterEqual, int64_t(segment_ids_shape.size()),
                              prim_name);
  CheckAndConvertUtils::Check("Length of segment_ids with 1th dimension", int64_t(segment_ids_shape[0]), kEqual,
                              int64_t(x_shape[0]), prim_name);
  if (x_shape[0] == 0) {
    MS_EXCEPTION(ValueError) << "For UnsortedSegmentProd, the input_x must hava value.";
  }
  auto num_segments_ptr = input_args[kInputIndex2]->BuildValue();
  (void)CheckAndConvertUtils::CheckInteger("segment_ids num_segments", GetValue<int64_t>(num_segments_ptr),
                                           kGreaterEqual, 1, prim_name);
  for (size_t i = 0; i < LongToSize(x_shape.size()); i++) {
    if (i == 0) {
      output_shape.push_back(GetValue<int64_t>(num_segments_ptr));
    } else {
      output_shape.push_back(x_shape[i]);
    }
  }
  if (input_x_shape_map[kMinShape].empty() && input_x_shape_map[kMaxShape].empty()) {
    return std::make_shared<abstract::Shape>(output_shape);
  }
  return std::make_shared<abstract::Shape>(output_shape, input_x_shape_map[kMinShape], input_x_shape_map[kMaxShape]);
}

TypePtr UnsortedSegmentProdInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::set<TypePtr> valid_segment_ids_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("segment_ids", input_args[kInputIndex1]->BuildType(),
                                                   valid_segment_ids_types, primitive->name());
  return CheckAndConvertUtils::CheckSubClass("input_x", input_args[0]->BuildType(), {kTensorType}, primitive->name());
}
}  // namespace

MIND_API_OPERATOR_IMPL(UnsortedSegmentProd, BaseOperator);
AbstractBasePtr UnsortedSegmentProdInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputIndex3, primitive->name());
  auto infer_shape = UnsortedSegmentProdInferShape(primitive, input_args);
  auto infer_type = UnsortedSegmentProdInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(UnsortedSegmentProd, prim::kPrimUnsortedSegmentProd, UnsortedSegmentProdInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore
