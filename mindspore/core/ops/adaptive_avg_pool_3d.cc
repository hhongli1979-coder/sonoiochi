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

#include "ops/adaptive_avg_pool_3d.h"

#include <algorithm>
#include <set>
#include <string>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kGenSpace = 10;
constexpr int64_t kOutputSizeLen = 3;
constexpr int64_t kOutputSizeD = 1;
constexpr int64_t kMaxShape = 100;

abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto output_size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  const int64_t input_num_dims = SizeToLong(x_shape.size());
  const int64_t output_size_dim = SizeToLong(output_size_shape.size());
  CheckAndConvertUtils::CheckInRange("x_dim", input_num_dims, kIncludeBoth, {4, 5}, op_name);
  CheckAndConvertUtils::CheckInteger("output_size_dim", output_size_dim, kEqual, kOutputSizeD, op_name);
  CheckAndConvertUtils::CheckInteger("output_size_num_elem", output_size_shape[0], kEqual, kOutputSizeLen, op_name);
  bool gen_value_succ = false;
  std::vector<int64_t> output_size_value_vec(kOutputSizeLen);
  auto output_size = input_args[1];
  MS_EXCEPTION_IF_NULL(output_size);
  if (output_size->isa<abstract::AbstractTensor>()) {
    const std::set<TypePtr> output_size_valid_types = {kInt32};
    (void)CheckAndConvertUtils::CheckTensorTypeValid("output_size dtype", output_size->BuildType(),
                                                     output_size_valid_types, op_name);
    auto output_size_value = output_size->BuildValue();
    MS_EXCEPTION_IF_NULL(output_size_value);
    if (!output_size_value->isa<None>() && !output_size_value->isa<AnyValue>()) {
      auto output_size_tensor = output_size_value->cast<tensor::TensorPtr>();
      const std::vector<int64_t> const_output_size_shape = output_size_tensor->shape_c();
      if (const_output_size_shape.size() == kOutputSizeD) {
        auto value = reinterpret_cast<int32_t *>(output_size_tensor->data_c());
        MS_EXCEPTION_IF_NULL(value);
        for (size_t i = 0; i < kOutputSizeLen; ++i) {
          if (value[i] >= 0) {
            output_size_value_vec[i] = value[i];
          } else {
            MS_EXCEPTION(ValueError) << "AdaptiveAvgPool3d expected output_size to have "
                                        "non-negative data, but got "
                                     << value[i];
          }
        }
        gen_value_succ = true;
      }
    }
  }
  if (!gen_value_succ) {
    MS_LOG(WARNING) << "Output_size tensor is not a const tensor";
    ShapeVector dynamic_shape(x_shape), min_shape(x_shape), max_shape(x_shape);
    for (int64_t i = 1; i <= kOutputSizeLen; ++i) {
      dynamic_shape.end()[-i] = abstract::Shape::SHP_ANY;
      min_shape.end()[-i] = 0;
      max_shape.end()[-i] = kMaxShape;
    }
    return std::make_shared<abstract::Shape>(dynamic_shape, min_shape, max_shape);
  } else {
    std::vector<int64_t> output_shape = x_shape;
    for (int i = 1; i <= output_size_shape[0]; i++) {
      output_shape.end()[-i] = output_size_value_vec.end()[-i];
    }
    return std::make_shared<abstract::Shape>(output_shape);
  }
  MS_EXCEPTION(ValueError) << "AdaptiveAvgPool3d generate shape value failed";
}

TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  auto x_dtype = input_args[0]->BuildType();
  auto output_size_dtype = input_args[1]->BuildType();
  const std::set<TypePtr> x_valid_types = {kInt8, kInt16, kInt32, kInt64, kUInt8, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> output_size_valid_types = {kInt32};
  CheckAndConvertUtils::CheckTensorTypeValid("x_dtype", x_dtype, x_valid_types, op_name);
  CheckAndConvertUtils::CheckTensorTypeValid("output_size_dtype", output_size_dtype, output_size_valid_types, op_name);
  return x_dtype;
}
}  // namespace

AbstractBasePtr AdaptiveAvgPool3dInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto types = InferType(primitive, input_args);
  auto shapes = InferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}
REGISTER_PRIMITIVE_EVAL_IMPL(AdaptiveAvgPool3d, prim::kPrimAdaptiveAvgPool3d, AdaptiveAvgPool3dInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
