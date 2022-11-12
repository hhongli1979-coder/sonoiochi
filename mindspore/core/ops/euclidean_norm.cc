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
#include "ops/euclidean_norm.h"
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <map>
#include "abstract/ops/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr EuclideanNormInferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  if (IsDynamic(x_shape)) {
    return std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeRankAny});
  }
  auto x_rank = SizeToLong(x_shape.size());
  (void)CheckAndConvertUtils::CheckInteger("rank of x", x_rank, kGreaterEqual, 1, op_name);

  auto axes_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto axes_rank = SizeToLong(axes_shape.size());
  (void)CheckAndConvertUtils::CheckInRange<int64_t>("rank of axes", axes_rank, kIncludeBoth, {0, 1}, op_name);

  auto axes_value = input_args[kInputIndex1]->BuildValue();
  MS_EXCEPTION_IF_NULL(axes_value);
  if (axes_value->isa<AnyValue>() || axes_value->isa<None>()) {
    return std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeRankAny});
  }

  auto axes_data = CheckAndConvertUtils::CheckTensorIntValue("axes", axes_value, op_name);
  auto keep_dims = GetValue<bool>(primitive->GetAttr("keep_dims"));
  std::set<int64_t> real_axes_data = {};
  ShapeVector output_shape = {};
  for (auto axes : axes_data) {
    (void)CheckAndConvertUtils::CheckInRange<int64_t>("value of axes", axes, kIncludeLeft, {-x_rank, x_rank}, op_name);
    auto real_axes = axes < 0 ? axes + x_rank : axes ;
    if (real_axes_data.find(real_axes) != real_axes_data.end()) {
      MS_EXCEPTION(ValueError) << "For " << op_name << ", 'axis' cannot contain duplicate dimensions.";
    }
    (void)real_axes_data.insert(real_axes);
  }

  if (keep_dims) {
    output_shape = x_shape;
    for (auto axes: real_axes_data) {
      output_shape[LongToSize(axes)] = 1;
    }
  } else {
    for (int64_t axes = 0; axes < x_rank; axes++) {
      if (real_axes_data.find(axes) == real_axes_data.end()) {
        (void)output_shape.emplace_back(x_shape[LongToSize(axes)]);
      }
    }
  }
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr EuclideanNormInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64, kUInt8, kUInt16, kUInt32,
                                         kUInt64, kInt8, kInt16, kInt32, kInt64, kComplex64, kComplex128};
  auto x_type = input_args[kInputIndex0]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim_name);
  const std::set<TypePtr> axes_valid_types = {kInt64, kInt32};
  auto axes_type = input_args[kInputIndex1]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("axes", axes_type, axes_valid_types, prim_name);
  return x_type;
}
}  // namespace

MIND_API_OPERATOR_IMPL(EuclideanNorm, BaseOperator);
AbstractBasePtr EuclideanNormInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) { 
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 2;
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto type = EuclideanNormInferType(primitive, input_args);
  auto shape = EuclideanNormInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_HOST_DEPENDS(kNameEuclideanNorm, {1});
REGISTER_PRIMITIVE_EVAL_IMPL(EuclideanNorm, prim::kPrimEuclideanNorm, EuclideanNormInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
