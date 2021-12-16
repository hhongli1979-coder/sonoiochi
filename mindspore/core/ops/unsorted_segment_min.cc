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
#include "ops/unsorted_segment_min.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr UnsortedSegmentMinInferShape(const PrimitivePtr &primitive, 
                                                const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("x_shape", SizeToLong(x_shape.size()), kGreaterThan, 0, prim_name);
  auto shape_vector = x_shape;
  auto segment_ids_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("segment_ids_shape", SizeToLong(segment_ids_shape.size()), kGreaterThan, 0,
                                           prim_name);
  CheckAndConvertUtils::Check("input_x", int64_t(x_shape.size()), kGreaterEqual, "segment_ids_shape",
                              int64_t(segment_ids_shape.size()), prim_name);
  if ((x_shape.end() != find(x_shape.begin(), x_shape.end(), -1)) &&
      (segment_ids_shape.end() != find(segment_ids_shape.begin(), segment_ids_shape.end(), -1))) {
    CheckAndConvertUtils::Check("segment_ids_shp", segment_ids_shape[0], kEqual, "x_shape", x_shape[0], prim_name);
  }
  size_t size_segment_ids_shp = segment_ids_shape.size();
  size_t size_x_shape = x_shape.size();
  for (size_t i = size_segment_ids_shp; i < size_x_shape; ++i) {
    (void)shape_vector.emplace_back(x_shape[i]);
  }
  return std::make_shared<abstract::Shape>(shape_vector);
}

TypePtr UnsortedSegmentMinInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const std::set<TypePtr> valid_num_segments_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTypeValid("num_segments", input_args[2]->BuildType(), valid_num_segments_types,
                                             prim_name);
  auto x_dtype = input_args[0]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_dtype, valid_types, prim_name);
  return x_dtype;
}
}  // namespace
AbstractBasePtr UnsortedSegmentMinInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  return abstract::MakeAbstract(UnsortedSegmentMinInferShape(primitive, input_args), 
                                UnsortedSegmentMinInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(UnsortedSegmentMin, prim::kPrimUnsortedSegmentMin, UnsortedSegmentMinInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore