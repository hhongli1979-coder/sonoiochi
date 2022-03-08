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
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
abstract::ShapePtr AffineGridInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto output_size_value = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(output_size_value);
  if (!input_args[0]->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION(TypeError) << "For " << prim_name << ", input argument[theta] must be tensor.";
  }
  if (!input_args[1]->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION(TypeError) << "For " << prim_name << ", input argument[output_size] must be tensor.";
  }
  std::vector<int64_t> output_shape;
  if (!output_size_value->isa<None>()) {
    constexpr int64_t theta_size = 3;
    constexpr int64_t outsize_size = 1;
    unsigned int output_size_shape_4 = 4;
    unsigned int output_size_shape_5 = 5;
    unsigned int theta_shape4_1 = 2;
    unsigned int theta_shape4_2 = 3;
    unsigned int theta_shape5_1 = 3;
    unsigned int theta_shape5_2 = 4;
    unsigned int dim0 = 0;
    unsigned int dim1 = 1;
    unsigned int dim2 = 2;
    auto theta_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
    auto output_size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
    (void)CheckAndConvertUtils::CheckInteger("theta_shape", theta_shape.size(), kEqual, theta_size, prim_name);
    (void)CheckAndConvertUtils::CheckInteger("output_size_shape", output_size_shape.size(), kEqual, outsize_size,
                                             prim_name);
    auto output_size = CheckAndConvertUtils::CheckTensorIntValue("output_size", output_size_value, prim_name);
    if (output_size_shape[dim0] == output_size_shape_4 && theta_shape[dim1] == theta_shape4_1 &&
        theta_shape[dim2] == theta_shape4_2) {
      int64_t N = output_size[0];
      int64_t H = output_size[2];
      int64_t W = output_size[3];
      output_shape = {N, H, W, 2};
    } else if (output_size_shape[dim0] == output_size_shape_5 && theta_shape[dim1] == theta_shape5_1 &&
               theta_shape[dim2] == theta_shape5_2) {
      int64_t N = output_size[0];
      int64_t D = output_size[2];
      int64_t H = output_size[3];
      int64_t W = output_size[4];
      output_shape = {N, D, H, W, 3};
    } else {
      MS_EXCEPTION(ValueError) << "theta's shape and out_size's dimensions must match.";
    }
  }
  return std::make_shared<abstract::Shape>(output_shape);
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
