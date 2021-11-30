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

#include "ops/sparse_segment_mean.h"
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t MAX_LEN = 1000000;
const size_t kone = 1;

abstract::ShapePtr SparseSegmentMeanInferShape(const PrimitivePtr &prim,
                                               const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto segment_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("indices_shape", indices_shape.size(), kEqual, kone, prim->name());
  (void)CheckAndConvertUtils::CheckInteger("segment_shape", segment_shape.size(), kEqual, kone, prim->name());
  if (x_shape.size() < 1) {
    MS_EXCEPTION(ValueError) << "Tensor input_x's rank less than 1.";
  }
  if (indices_shape[0] != segment_shape[0]) {
    MS_EXCEPTION(ValueError) << "Tensor input_indices&input_segment_ids's ranks mismatch";
  }
  if (indices_shape[0] > x_shape[0]) {
    MS_EXCEPTION(ValueError) << "Indeices out of range.";
  }
  if (segment_shape[0] > x_shape[0]) {
    MS_EXCEPTION(ValueError) << "Segment_ids out of range.";
  }
  if (input_args[2]->isa<abstract::AbstractTensor>() && !input_args[2]->BuildValue()->isa<AnyValue>() &&
      !input_args[2]->BuildValue()->isa<None>()) {
    auto segment_value = input_args[2]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(segment_value);
    auto segment_value_ptr = segment_value->BuildValue();
    MS_EXCEPTION_IF_NULL(segment_value_ptr);
    auto segment_value_ptr_tensor =
      CheckAndConvertUtils::CheckTensorIntValue("segment_value_ptr", segment_value_ptr, prim->name());
    auto segment_last_value = static_cast<int32_t>(segment_value_ptr_tensor.back()) + kone;
    ShapeVector out_shape = x_shape;
    int64_t y_length_value = 0;
    if (segment_last_value < 0) {
      MS_EXCEPTION(ValueError) << "Input segment_ids must >= 0!";
    } else {
      y_length_value = static_cast<int32_t>(segment_last_value);
      out_shape[0] = y_length_value;
      return std::make_shared<abstract::Shape>(out_shape);
    }
  } else {
    ShapeVector out_shape = {abstract::Shape::SHP_ANY};
    ShapeVector infer_shape_min = {0};
    ShapeVector infer_shape_max = {MAX_LEN};
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
}

TypePtr SparseSegmentMeanInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto x_type = input_args[0]->BuildType();
  auto indices_type = input_args[1]->BuildType();
  auto segment_type = input_args[2]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64};
  std::map<std::string, TypePtr> types;
  CheckAndConvertUtils::CheckTensorTypeValid("input_dtype", x_type, valid_types, prim->name());
  (void)types.emplace("indices_dtype", indices_type);
  (void)types.emplace("segment_dtype", segment_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kInt32}, prim->name());
  return input_args[0]->BuildType();
}
}  // namespace

AbstractBasePtr SparseSegmentMeanInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &prim,
                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto types = SparseSegmentMeanInferType(prim, input_args);
  auto shapes = SparseSegmentMeanInferShape(prim, input_args);
  return abstract::MakeAbstract(shapes, types);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseSegmentMean, prim::kPrimSparseSegmentMean, SparseSegmentMeanInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
