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

#include <set>
#include <vector>
#include <memory>
#include "ops/extract_glimpse.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ExtractGlimpseInferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  // auto size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  // auto offsets_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  auto size_value = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(size_value);
  auto size_value_tensor = size_value->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(size_value_tensor);
  int32_t *size_data = (int32_t *)size_value_tensor->data_c();
  int32_t g_height = size_data[0], g_width = size_data[1];
  int64_t batch_cnt = input_shape[0];
  int64_t channels = input_shape.back();
  vector<int64_t> output_shape{batch_cnt, g_height, g_width, channels};
  return std::make_shared<abstract::Shape>(output_shape);
}
TypePtr ExtractGlimpseInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto res = input_args[0]->BuildType();
  return res;
}
}  // namespace
AbstractBasePtr ExtractGlimpseInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = ExtractGlimpseInferType(primitive, input_args);
  auto infer_shape = ExtractGlimpseInferShape(primitive, input_args);
  // return std::make_shared<abstract::AbstractTensor>(infer_type, infer_shape);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ExtractGlimpse, prim::kPrimExtractGlimpse, ExtractGlimpseInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
