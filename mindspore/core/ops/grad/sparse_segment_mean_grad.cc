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

#include "ops/grad/sparse_segment_mean_grad.h"
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
namespace {
const size_t kone = 1;
const size_t ktwo = 2;
const size_t kfour = 4;
const int64_t MAX_LEN = 1000000;

TypePtr SparseSegmentMeanGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  (void)CheckAndConvertUtils::CheckTensorTypeValid("dout", input_args[0]->BuildType(), {kFloat32, kFloat64},
                                                   prim->name());
  std::map<std::string, TypePtr> types;
  (void)types.emplace("indices", input_args[1]->BuildType());
  (void)types.emplace("segment_ids", input_args[2]->BuildType());
  (void)types.emplace("output_dim0", input_args[3]->BuildType());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kInt32}, prim->name());
  return input_args[0]->BuildType();
}

abstract::ShapePtr SparseSegmentMeanGradInferShape(const PrimitivePtr &prim,
                                                   const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto segment_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  auto dim0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
  if (x_shape.size() < 1) {
    MS_EXCEPTION(ValueError) << "Tensor dout's rank less than 1";
  }
  if (dim0_shape.size() != 0) {
    MS_EXCEPTION(ValueError) << "Tensor outputdim0 should be a scalar.";
  }
  if (indices_shape[0] != segment_shape[0]) {
    MS_EXCEPTION(ValueError) << "Tensor indices & segment_ids's ranks mismatch";
  }
  if (indices_shape[0] > x_shape[0]) {
    MS_EXCEPTION(ValueError) << "Indeices out of range.";
  }
  if (segment_shape[0] > x_shape[0]) {
    MS_EXCEPTION(ValueError) << "Segment_ids out of range.";
  }
  if (input_args[3]->isa<abstract::AbstractTensor>() && !input_args[3]->BuildValue()->isa<AnyValue>() &&
      !input_args[3]->BuildValue()->isa<None>()) {
    auto dim0_value = input_args[3]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(dim0_value);
    auto dim0_value_ptr = dim0_value->BuildValue();
    MS_EXCEPTION_IF_NULL(dim0_value_ptr);
    auto dim0_value_ptr_tensor =
      CheckAndConvertUtils::CheckTensorIntValue("dim0_value_ptr", dim0_value_ptr, prim_name);
    auto y_dim0_value = dim0_value_ptr_tensor[0];
    ShapeVector out_shape = x_shape;
    int64_t y_dim0_value_int = 0;
    if (y_dim0_value <= 0) {
      MS_EXCEPTION(ValueError) << "Input output_dim0 must > 0!";
    } else {
      y_dim0_value_int = static_cast<int32_t>(y_dim0_value);
      out_shape[0] = y_dim0_value_int;
      return std::make_shared<abstract::Shape>(out_shape);
    }
  } else {
    ShapeVector out_shape = {abstract::Shape::SHP_ANY};
    ShapeVector infer_shape_min = {0};
    ShapeVector infer_shape_max = {MAX_LEN};
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
}
}  // namespace

AbstractBasePtr SparseSegmentMeanGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &prim,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto types = SparseSegmentMeanGradInferType(prim, input_args);
  auto shapes = SparseSegmentMeanGradInferShape(prim, input_args);
  return abstract::MakeAbstract(shapes, types);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseSegmentMeanGrad, prim::kPrimSparseSegmentMeanGrad, SparseSegmentMeanGradInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore
