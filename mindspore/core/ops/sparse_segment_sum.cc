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

#include "ops/sparse_segment_sum.h"
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t MAX_LEN = 1000000;
const size_t kone = 1;

abstract::ShapePtr SparseSegmentSumInferShape(const PrimitivePtr &prim,
                                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto segment_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("indices_shape", indices_shape.size(), kEqual, kone, prim->name());
  (void)CheckAndConvertUtils::CheckInteger("segment_ids_shape", segment_shape.size(), kEqual, kone, prim->name());
  if (x_shape.size() < kone) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", rank of x cannot less than 1.";
  }
  if (indices_shape[0] != segment_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", indices and segment_ids's ranks mismatch.";
  }
  if (indices_shape[0] > x_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", indices out of range.";
  }
  if (input_args[kInputIndex2]->isa<abstract::AbstractTensor>() &&
      !input_args[kInputIndex2]->BuildValue()->isa<AnyValue>() &&
      !input_args[kInputIndex2]->BuildValue()->isa<None>()) {
    auto segment_value = input_args[kInputIndex2]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(segment_value);
    auto segment_value_ptr = segment_value->BuildValue();
    MS_EXCEPTION_IF_NULL(segment_value_ptr);
    auto segment_value_ptr_tensor =
      CheckAndConvertUtils::CheckTensorIntValue("segment_value_ptr", segment_value_ptr, prim_name);
    auto segment_last_value = segment_value_ptr_tensor.back() + kone;
    ShapeVector out_shape = x_shape;
    if (segment_last_value < 0) {
      MS_EXCEPTION(ValueError) << "For " << prim_name << ",input segment_ids must bigger than or equal to 0.";
    } else {
      out_shape[0] = segment_last_value;
      return std::make_shared<abstract::Shape>(out_shape);
    }
  } else {
    ShapeVector out_shape = {abstract::Shape::SHP_ANY};
    ShapeVector infer_shape_min = {0};
    ShapeVector infer_shape_max = {MAX_LEN};
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
}

TypePtr SparseSegmentSumInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  auto x_type = input_args[kInputIndex0]->BuildType();
  auto indices_type = input_args[kInputIndex1]->BuildType();
  auto segment_type = input_args[kInputIndex2]->BuildType();
  const std::set<TypePtr> valid_types = {kInt8, kInt16, kInt32, kInt64, kUInt8, kUInt16, kFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim_name);
  std::map<std::string, TypePtr> types;
  (void)types.emplace("indices", indices_type);
  (void)types.emplace("segment_ids", segment_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kInt32}, prim_name);
  return input_args[kInputIndex0]->BuildType();
}
}  // namespace

AbstractBasePtr SparseSegmentSumInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &prim,
                                      const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto types = SparseSegmentSumInferType(prim, input_args);
  auto shapes = SparseSegmentSumInferShape(prim, input_args);
  return abstract::MakeAbstract(shapes, types);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseSegmentSum, prim::kPrimSparseSegmentSum, SparseSegmentSumInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
