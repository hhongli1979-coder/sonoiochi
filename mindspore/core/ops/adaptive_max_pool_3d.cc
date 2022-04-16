/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "ops/adaptive_max_pool_3d.h"
#include <algorithm>
#include <set>
#include <memory>
#include <numeric>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr auto kNameAdaptiveMaxPool3d = "AdaptiveMaxPool3d";

abstract::TupleShapePtr AdaptiveMaxPool3dInferShape(const PrimitivePtr &primitive, 
                                                    const std::vector<AbstractBasePtr> &input_args) {
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto output_size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  const int64_t input_num_dims = SizeToLong(x_shape.size());
  const int64_t output_size_dim = SizeToLong(output_size_shape.size());
  CheckAndConvertUtils::CheckInRange("x_dim", input_num_dims, kIncludeBoth, {4, 5}, kNameAdaptiveMaxPool3d);
  CheckAndConvertUtils::CheckInteger("output_size_dim", output_size_dim, kEqual, 1, kNameAdaptiveMaxPool3d);
  const int64_t kOutputSizeNumElem = 3;
  CheckAndConvertUtils::CheckInteger("output_size_num_elem", output_size_shape[0], kEqual, kOutputSizeNumElem,
                                     kNameAdaptiveMaxPool3d);

  auto output_size = input_args[1];
  MS_EXCEPTION_IF_NULL(output_size);
  std::shared_ptr<mindspore::abstract::Shape> out_shape_ptr;

  auto output_size_value = output_size->BuildValue();
  if (output_size->isa<abstract::AbstractTensor>() && !output_size_value->isa<None>() &&
      !output_size_value->isa<AnyValue>()) {
    const std::set<TypePtr> output_size_valid_types = {kInt32};
    (void)CheckAndConvertUtils::CheckTensorTypeValid("output_size dtype", output_size->BuildType(),
                                                     output_size_valid_types, kNameAdaptiveMaxPool3d);
    MS_EXCEPTION_IF_NULL(output_size_value);
    auto output_size_tensor = output_size_value->cast<tensor::TensorPtr>();
    const std::vector<int64_t> const_output_size_shape = output_size_tensor->shape_c();
    if (const_output_size_shape.size() == 1 && const_output_size_shape[0] == kOutputSizeNumElem) {
      auto value = reinterpret_cast<int32_t *>(output_size_tensor->data_c());
      std::vector<int64_t> out_shape = x_shape;
      const int64_t kNumDims = 3;
      for (int64_t i = 1; i <= kNumDims; ++i) {
        out_shape.end()[-i] = std::max<int64_t>(1, value[kNumDims - i]);
      }
      out_shape_ptr = std::make_shared<abstract::Shape>(out_shape);
    }
  } else {
    const int64_t kNumDims = 3;
    const int64_t MAX_LEN = 100;
    std::vector<int64_t> out_shape(x_shape.size(), abstract::Shape::SHP_ANY);
    std::vector<int64_t> infer_shape_min = x_shape;
    std::vector<int64_t> infer_shape_max = x_shape;
    for (int64_t i = 1; i <= kNumDims; ++i) {
      infer_shape_min.end()[-1] = 1;
      infer_shape_max.end()[-1] = MAX_LEN;
    }
    out_shape_ptr = std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{out_shape_ptr, out_shape_ptr});
}

TuplePtr AdaptiveMaxPool3dInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto x_dtype = input_args[0]->BuildType();
  auto output_size_dtype = input_args[1]->BuildType();
  const std::set<TypePtr> x_valid_types = {kInt8,   kInt16,  kInt32,   kInt64,   kUInt8,  kUInt16,
                                           kUInt32, kUInt64, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> output_size_valid_types = {kInt32};
  CheckAndConvertUtils::CheckTensorTypeValid("x_dtype", x_dtype, x_valid_types, kNameAdaptiveMaxPool3d);
  CheckAndConvertUtils::CheckTensorTypeValid("output_size_dtype", output_size_dtype, output_size_valid_types,
                                             kNameAdaptiveMaxPool3d);
  return std::make_shared<Tuple>(std::vector<TypePtr>{x_dtype, output_size_dtype});
}
}  // namespace

MIND_API_BASE_IMPL(AdaptiveMaxPool3d, PrimitiveC, BaseOperator);
AbstractBasePtr AdaptiveMaxPool3dInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  constexpr int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto types = AdaptiveMaxPool3dInferType(primitive, input_args);
  auto shapes = AdaptiveMaxPool3dInferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}
REGISTER_PRIMITIVE_EVAL_IMPL(AdaptiveMaxPool3d, prim::kPrimAdaptiveMaxPool3d, AdaptiveMaxPool3dInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore