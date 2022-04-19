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
#include "abstract/ops/primitive_infer_map.h"
#include "abstract/abstract_value.h"
#include "abstract/param_validator.h"
#include "abstract/dshape.h"
#include "abstract/utils.h"
#include "abstract/infer_functions.h"
#include "abstract/param_validator.h"
#include "utils/shape_utils.h"
#include "utils/anf_utils.h"


namespace mindspore {
namespace ops {
namespace {
int64_t GetUnsortedSegmentOpScalarArg(const std::vector<AbstractBasePtr> &input_args, const PrimitivePtr &primitive) {
  int64_t num_segments_value = 0;
  auto prim_name = primitive->name();
  auto num_segments = CheckAndConvertUtils::CheckArgs<abstract::AbstractScalar>(prim_name, input_args, 2);
  if (num_segments->GetTypeTrack()->type_id() == TypeId::kNumberTypeInt64) {
    num_segments_value = GetValue<int64_t>(num_segments->BuildValue());
  } else {
    num_segments_value = GetValue<int32_t>(num_segments->BuildValue());
  }
  return num_segments_value;
}

abstract::ShapePtr UnsortedSegmentMinInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", int64_t(input_args.size()), kEqual, 3, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  MS_EXCEPTION_IF_NULL(x);
  MS_EXCEPTION_IF_NULL(x->shape());

  auto segment_ids = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  MS_EXCEPTION_IF_NULL(segment_ids);
  MS_EXCEPTION_IF_NULL(segment_ids->shape());

  
  auto segment_ids_shape = segment_ids->shape()->shape();
  bool x_is_dyn = (!x->shape()->min_shape().empty() && !x->shape()->max_shape().empty());
  bool ids_is_dyn = (!segment_ids->shape()->min_shape().empty() && !segment_ids->shape()->max_shape().empty());
  bool op_is_dynamic = x_is_dyn || ids_is_dyn;
  auto x_shape = x->shape()->shape();
  ShapeVector shape;

  auto num_segments_value = GetUnsortedSegmentOpScalarArg(input_args, primitive);
  if (num_segments_value <= 0) {
    MS_LOG(EXCEPTION) << "num_segments must be > 0 in UnsortedSegmentMin";
  }
  shape.emplace_back(num_segments_value);
  shape.insert(shape.end(), x_shape.begin() + segment_ids_shape.size(), x_shape.end());
  if (!op_is_dynamic) {  // not dynamic
    if (x_shape[0] != segment_ids_shape[0]) {
      MS_LOG(EXCEPTION) << "Length of segment_ids must match first value of x shape UnsortedSegmentMin";
    }
    return std::make_shared<abstract::Shape>(shape);
  }

  ShapeVector min_shape;
  ShapeVector max_shape;
  min_shape.emplace_back(num_segments_value);
  max_shape.emplace_back(num_segments_value);
  bool x_any_shape = std::any_of(x_shape.begin(), x_shape.end(), [](int64_t dim) { return dim == abstract::Shape::SHP_ANY; });
  bool ids_any_shape =
    std::any_of(segment_ids_shape.begin(), segment_ids_shape.end(), [](int64_t dim) { return dim == abstract::Shape::SHP_ANY; });
  if (!x_any_shape && !ids_any_shape) {  // only validate when shapes fully known
    if (x_shape[0] != segment_ids_shape[0]) {
      MS_LOG(EXCEPTION) << "Length of segment_ids must match first value of x shape UnsortedSegmentMin";
    }
  }

  ShapeVector x_shape_min;
  ShapeVector x_shape_max;
  x_shape_min = (x_is_dyn) ? x->shape()->min_shape() : x->shape()->shape();
  x_shape_max = (x_is_dyn) ? x->shape()->max_shape() : x->shape()->shape();
  min_shape.insert(min_shape.end(), x_shape_min.begin() + segment_ids_shape.size(), x_shape_min.end());
  max_shape.insert(max_shape.end(), x_shape_max.begin() + segment_ids_shape.size(), x_shape_max.end());
  return std::make_shared<abstract::Shape>(shape, min_shape, max_shape);

  // auto shape_map_x = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  // auto in_shape_x = shape_map_x[kShape];
  // auto min_shape_x = shape_map_x[kMinShape];
  // auto max_shape_x = shape_map_x[kMaxShape];

  // auto shape_map_ids = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape());
  // auto in_shape_ids = shape_map_ids[kShape];
  // auto min_shape_ids = shape_map_ids[kMinShape];
  // auto max_shape_ids = shape_map_ids[kMaxShape];

  // bool x_is_dyn = (min_shape_x.size() != 0 && max_shape_x.size() != 0);
  // bool ids_is_dyn = (min_shape_ids.size() != 0 && max_shape_ids.size() != 0);
  // bool op_is_dynamic = x_is_dyn || ids_is_dyn;

  // auto x_dtype = input_args[0]->BuildType();


  // if (!op_is_dynamic) {  
  //   if (x_shape[0] != segment_ids_shape[0]) {
  //     MS_LOG(EXCEPTION) << "Length of segment_ids must match first value of x shape UnsortedSegmentMin";
  //   }
  //   return std::make_shared<AbstractTensor>(x->element(), std::make_shared<Shape>(shape));
  // }
}


TypePtr UnsortedSegmentMinInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto x_dtype = input_args[0]->BuildType();
  auto segment_ids_dtype = input_args[1]->BuildType();
  const std::set<TypePtr> valid_types_x = {kFloat16, kFloat32, kInt32};
  const std::set<TypePtr> valid_types_segment_ids = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_dtype, valid_types_x, primitive->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("segment_ids", segment_ids_dtype, valid_types_segment_ids, primitive->name());
  (void)CheckAndConvertUtils::CheckSubClass("num_segments", input_args[2]->BuildType(), {kNumberTypeInt32, kNumberTypeInt64}, primitive->name());
  return x_dtype;
}
} // namespace

AbstractBasePtr UnsortedSegmentMinInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<abstract::AbstractBasePtr> &input_args) {
  auto infer_type = UnsortedSegmentMinInferType(primitive, input_args);
  auto infer_shape = UnsortedSegmentMinInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);                
}

MIND_API_BASE_IMPL(UnsortedSegmentMin, PrimitiveC, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(UnsortedSegmentMin, prim::kPrimUnsortedSegmentMin, UnsortedSegmentMinInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
