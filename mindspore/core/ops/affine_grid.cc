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

#include "ops/affine_grid.h"
#include <memory>
#include <string>
#include <set>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
void Check(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  const uint32_t kInputDims_ = 1;
  if (!input_args[0]->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION(TypeError) << "For " << prim_name << ", input argument[theta] must be tensor.";
  }
  if (!input_args[1]->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION(TypeError) << "For " << prim_name << ", input argument[output_size] must be tensor.";
  }
  auto shape_ptr_ = std::make_shared<abstract::Shape>(
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape]);
  auto shape_v_ = shape_ptr_->shape();
  if (shape_v_.size() != kInputDims_) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", the input tensor must be a 1-D tensor.";
  }
}

abstract::ShapePtr AffineGridInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto output_size_value = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(output_size_value);
  Check(primitive, input_args);
  auto shape_ptr = std::make_shared<abstract::Shape>(
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape]);
  auto shape_v = shape_ptr->shape();
  auto max_length_ptr = primitive->GetAttr("max_length");
  MS_EXCEPTION_IF_NULL(max_length_ptr);
  int64_t max_length = GetValue<int64_t>(max_length_ptr);
  auto input_shape = input_args[1]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(input_shape);
  auto input_shape_value_ptr = input_shape->BuildValue();
  MS_EXCEPTION_IF_NULL(input_shape_value_ptr);
  auto input_shape_tensor = input_shape_value_ptr->cast<tensor::TensorPtr>();
  std::vector<int64_t> output_shape;
  if (!output_size_value->isa<AnyValue>() && !output_size_value->isa<None>()) {
    constexpr int64_t theta_size = 3;
    constexpr int64_t output_size_size = 1;
    auto shape_m = 1;
    auto input_shape_ptr = reinterpret_cast<int32_t *>(input_shape_tensor->data_c());
    for (unsigned i = 0; i < shape_v[0]; ++i) {
      if (input_shape_ptr[i] > 0) {
        if (i == 0 || i == shape_v[0] - 1 || i == shape_v[0] - kInputIndex2) {
          shape_m *= input_shape_ptr[i];
        }
      } else {
        MS_EXCEPTION(ValueError) << "For AffineGrid, each dimension must be greater than 0, but get "
                                 << input_shape_ptr[i] << ".";
      }
    }
    auto theta_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
    auto output_size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
    (void)CheckAndConvertUtils::CheckInteger("theta", theta_shape.size(), kEqual, theta_size, prim_name);
    (void)CheckAndConvertUtils::CheckInteger("output_size_shape", output_size_shape.size(), kEqual, output_size_size,
                                             prim_name);
    auto output_size = CheckAndConvertUtils::CheckTensorIntValue("output_size", output_size_value, prim_name);
    if ((theta_shape[kInputIndex1] == kInputIndex2 && theta_shape[kInputIndex2] != kInputIndex3) ||
        (theta_shape[kInputIndex1] == kInputIndex3 && theta_shape[kInputIndex2] != kInputIndex4)) {
      MS_EXCEPTION(ValueError) << "For AffineGrid, theta's shape must be [N, 2, 3] or [N, 3, 4], but got [N, "
                               << theta_shape[kInputIndex1] << ", " << theta_shape[kInputIndex2] << "].";
    }
    if (output_size[kInputIndex0] != theta_shape[kInputIndex0]) {
      MS_EXCEPTION(ValueError) << "For AffineGrid, the output_size[0] should be equal to the shape[0] of theta, "
                               << "but got the output_size[0] is " << output_size[kInputIndex0]
                               << " and the shape[0] of theta is " << theta_shape[kInputIndex0] << ".";
    }
    if (output_size_shape[kInputIndex0] != kInputIndex4 && output_size_shape[kInputIndex0] != kInputIndex5) {
      MS_EXCEPTION(ValueError) << "For AffineGrid, output_size's dimensions must be 4 or 5, but got "
                               << output_size_shape[kInputIndex0] << ".";
    }
    if ((output_size_shape[kInputIndex0] + theta_shape[kInputIndex1]) == kInputIndex6) {
      int64_t N = output_size[0];
      int64_t H = output_size[2];
      int64_t W = output_size[3];
      output_shape = {N, H, W, kInputIndex2};
      shape_m *= kInputIndex2;
    } else if ((output_size_shape[kInputIndex0] + theta_shape[kInputIndex1]) == kInputIndex8) {
      int64_t N = output_size[0];
      int64_t D = output_size[2];
      int64_t H = output_size[3];
      int64_t W = output_size[4];
      output_shape = {N, D, H, W, kInputIndex3};
      shape_m *= kInputIndex3;
    } else {
      MS_EXCEPTION(ValueError) << "For AffineGrid, if theta's shape is [N, 2, 3], "
                                  "output_size's size must be 4; if theta's shape is [N, 3, 4], output_size's size "
                                  "must be 5. but got the shape is [N, "
                               << theta_shape[kInputIndex1] << ", " << theta_shape[kInputIndex2]
                               << "] and the output_size's size is " << output_size_shape[kInputIndex0] << ".";
    }
    if (shape_m > max_length) {
      MS_EXCEPTION(ValueError) << "The number of elements of output must be less than max length: " << max_length
                               << ", but got " << shape_m
                               << "! The shape of  output should be reduced or max_length should be increased";
    }
    return std::make_shared<abstract::Shape>(output_shape);
  } else {
    const uint32_t input_shapes = static_cast<uint32_t>(std::pow(max_length, 1.0 / shape_v[0]));
    ShapeVector shape_min;
    ShapeVector shape_max;
    for (unsigned int i = 0; i < kInputIndex4; i++) {
      output_shape.push_back(abstract::Shape::SHP_ANY);
      shape_min.push_back(0);
      shape_max.push_back(input_shapes);
    }
    return std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
  }
}

TypePtr AffineGridInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  const std::string op_name = prim->name();
  auto theta_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(theta_type);
  const std::set<TypePtr> theta_valid_types = {kFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("theta", theta_type, theta_valid_types, op_name);
  auto output_size_type = input_args[1]->BuildType();
  MS_EXCEPTION_IF_NULL(output_size_type);
  const std::set<TypePtr> output_size_valid_types = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("output_size", output_size_type, output_size_valid_types, op_name);
  return theta_type;
}
}  // namespace

MIND_API_OPERATOR_IMPL(AffineGrid, BaseOperator);
AbstractBasePtr AffineGridInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputNum, primitive->name());
  auto infer_type = AffineGridInferType(primitive, input_args);
  auto infer_shape = AffineGridInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(AffineGrid, prim::kPrimAffineGrid, AffineGridInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
