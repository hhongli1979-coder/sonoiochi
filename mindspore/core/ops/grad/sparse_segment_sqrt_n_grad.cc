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

#include "ops/grad/sparse_segment_sqrt_n_grad.h"
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kIndex0 = 0;
constexpr size_t kIndex1 = 1;
constexpr size_t kIndex2 = 2;
constexpr size_t kIndex3 = 3;
constexpr size_t kIndex4 = 4;

abstract::ShapePtr SparseSegmentSqrtNGradInferShape(const PrimitivePtr &prim,
                                                    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  auto max_length_ptr = prim->GetAttr("max_length");
  MS_EXCEPTION_IF_NULL(max_length_ptr);
  int64_t max_length = GetValue<int64_t>(max_length_ptr);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndex0]->BuildShape())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndex1]->BuildShape())[kShape];
  auto segment_ids_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndex2]->BuildShape())[kShape];
  auto output_dim0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIndex3]->BuildShape())[kShape];
  if (x_shape.size() < kIndex1) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', tensor x's rank less than 1";
  }
  if (output_dim0_shape.size() != kIndex0) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', tensor outputdim0 should be a scalar.";
  }
  if (indices_shape[kIndex0] != segment_ids_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', tensor indices & segment_ids's ranks mismatch";
  }
  if (indices_shape[kIndex0] > x_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', indices out of range.";
  }
  if (segment_ids_shape[kIndex0] > x_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', segment_ids out of range.";
  }
  if (input_args[kIndex3]->isa<abstract::AbstractTensor>() && !input_args[kIndex3]->BuildValue()->isa<AnyValue>() &&
      !input_args[kIndex3]->BuildValue()->isa<None>()) {
    std::cout << "动态shape2";
    auto output_dim0_value = input_args[kIndex3]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(output_dim0_value);
    auto output_dim0_value_ptr = output_dim0_value->BuildValue();
    MS_EXCEPTION_IF_NULL(output_dim0_value_ptr);
    auto output_dim0_value_ptr_tensor =
      CheckAndConvertUtils::CheckTensorIntValue("output_dim0_value_ptr", output_dim0_value_ptr, prim_name);
    std::cout << "校验int tensor";
    auto y_dim0_value = static_cast<size_t>(output_dim0_value_ptr_tensor[kIndex0]) + kIndex1;
    ShapeVector y_shape = x_shape;
    if (y_dim0_value <= kIndex1) {
      MS_EXCEPTION(ValueError) << "Input output_dim0 must > 0!";
    } else {
      y_shape[kIndex0] = y_dim0_value;
      return std::make_shared<abstract::Shape>(y_shape);
    }
    ShapeVector infer_shape_min = {kIndex0};
    ShapeVector infer_shape_max = {max_length};
    return std::make_shared<abstract::Shape>(y_shape, infer_shape_min, infer_shape_max);
  } else {
    ShapeVector y_shape = {abstract::Shape::SHP_ANY};
    ShapeVector infer_shape_min = {kIndex0};
    ShapeVector infer_shape_max = {max_length};
    std::cout << "动态shape1";
    return std::make_shared<abstract::Shape>(y_shape, infer_shape_min, infer_shape_max);
  }
}

TypePtr SparseSegmentSqrtNGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto x_type = input_args[kIndex0]->BuildType();
  auto indices_type = input_args[kIndex1]->BuildType();
  auto segment_ids_type = input_args[kIndex2]->BuildType();
  auto output_dim0_type = input_args[kIndex3]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, {kFloat16, kFloat32, kFloat64}, prim->name());
  std::map<std::string, TypePtr> types;
  (void)types.emplace("indices", indices_type);
  (void)types.emplace("segment_ids", segment_ids_type);
  (void)types.emplace("output_dim0", output_dim0_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kInt32}, prim->name());
  return input_args[kIndex0]->BuildType();
}
}  // namespace

MIND_API_BASE_IMPL(SparseSegmentSqrtNGrad, PrimitiveC, BaseOperator);
AbstractBasePtr SparseSegmentSqrtNGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &prim,
                                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const int64_t input_num = kIndex4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, prim_name);
  auto types = SparseSegmentSqrtNGradInferType(prim, input_args);
  auto shapes = SparseSegmentSqrtNGradInferShape(prim, input_args);
  return abstract::MakeAbstract(shapes, types);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseSegmentSqrtNGrad, prim::kPrimSparseSegmentSqrtNGrad, SparseSegmentSqrtNGradInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore
