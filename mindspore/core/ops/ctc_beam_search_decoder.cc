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

#include "ops/ctc_beam_search_decoder.h"
#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr CTCBeamSearchDecoderInferShape(const PrimitivePtr &primitive,
                                                       const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  auto inputs_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto sequence_length_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];

  int64_t max_time = inputs_shape[kInputIndex0];
  int64_t batch_size = inputs_shape[kInputIndex1];
  int64_t top_paths = GetValue<int64_t>(primitive->GetAttr("top_paths"));

  constexpr size_t shape_3d = 3;
  constexpr size_t shape_1d = 1;
  (void)CheckAndConvertUtils::CheckValue("inputs_shape", inputs_shape.size(), kEqual, shape_3d, op_name);
  (void)CheckAndConvertUtils::CheckValue("sequence_length_shape", sequence_length_shape.size(), kEqual, shape_1d,
                                         op_name);
  (void)CheckAndConvertUtils::CheckValue("sequence_length_shape", sequence_length_shape[kInputIndex0], kEqual,
                                         batch_size, op_name);

  abstract::BaseShapePtrList shapes;
  // decoded_indices
  for (int64_t idx = 0; idx < top_paths; ++idx) {
    ShapeVector idx_shape = {-1, 2};
    ShapeVector idx_shape_min = {0, 2};
    ShapeVector idx_shape_max = {max_time, 2};
    shapes.emplace_back(std::make_shared<abstract::Shape>(idx_shape, idx_shape_min, idx_shape_max));
  }
  // decoded_values
  for (int64_t idx = 0; idx < top_paths; ++idx) {
    ShapeVector idx_shape = {-1};
    ShapeVector idx_shape_min = {0};
    ShapeVector idx_shape_max = {max_time};
    shapes.emplace_back(std::make_shared<abstract::Shape>(idx_shape, idx_shape_min, idx_shape_max));
  }
  // decoded_shape
  for (int64_t idx = 0; idx < top_paths; ++idx) {
    ShapeVector idx_shape = {2};
    shapes.emplace_back(std::make_shared<abstract::Shape>(idx_shape));
  }
  // log_probability
  ShapeVector log_shape = {batch_size, top_paths};
  shapes.emplace_back(std::make_shared<abstract::Shape>(log_shape));

  return std::make_shared<abstract::TupleShape>(shapes);
}

TuplePtr CTCBeamSearchDecoderInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  const std::set<TypePtr> inputs_valid_types = {kFloat32, kFloat64};
  const std::set<TypePtr> sequence_length_valid_types = {kInt32};
  auto inputs_type = CheckAndConvertUtils::CheckTensorTypeValid("inputs", input_args[kInputIndex0]->BuildType(),
                                                                inputs_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("sequence_length", input_args[kInputIndex1]->BuildType(),
                                                   sequence_length_valid_types, op_name);
  auto top_paths_ptr = primitive->GetAttr("top_paths");
  MS_EXCEPTION_IF_NULL(top_paths_ptr);
  int64_t top_paths = GetValue<int64_t>(top_paths_ptr);
  TypePtrList types;
  // decoded_indices
  for (int64_t idx = 0; idx < top_paths; ++idx) {
    types.emplace_back(kInt64);
  }
  // decoded_values
  for (int64_t idx = 0; idx < top_paths; ++idx) {
    types.emplace_back(kInt64);
  }
  // decoded_shape
  for (int64_t idx = 0; idx < top_paths; ++idx) {
    types.emplace_back(kInt64);
  }
  // log_probability
  types.emplace_back(inputs_type);
  return std::make_shared<Tuple>(types);
}
}  // namespace

AbstractBasePtr CTCBeamSearchDecoderInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  constexpr int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, input_num, op_name);
  // check both input are Tensor
  (void)CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, kInputIndex0);
  (void)CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, kInputIndex1);
  auto types = CTCBeamSearchDecoderInferType(primitive, input_args);
  auto shapes = CTCBeamSearchDecoderInferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}

MIND_API_OPERATOR_IMPL(CTCBeamSearchDecoder, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(CTCBeamSearchDecoder, prim::kPrimCTCBeamSearchDecoder, CTCBeamSearchDecoderInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore
