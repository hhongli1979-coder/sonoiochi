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

#include "ops/grad/fractional_avg_pool_grad.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include <map>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kInpuSizes = 4;
constexpr size_t kInpuDims = 1;
abstract::ShapePtr FractionalAvgPoolGradInferShape(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto max_length_ptr = primitive->GetAttr("max_length");
  MS_EXCEPTION_IF_NULL(max_length_ptr);
  int64_t max_length = GetValue<int64_t>(max_length_ptr);

  auto out_backprop_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->GetShapeTrack())[kShape];
  auto row_pooling_sequence_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->GetShapeTrack())[kShape];
  auto col_pooling_sequence_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->GetShapeTrack())[kShape];
  if (IsDynamicRank(out_backprop_shape) || IsDynamicRank(row_pooling_sequence_shape) ||
      IsDynamicRank(col_pooling_sequence_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{-1, -1, -1, -1});
  }

  constexpr size_t kOutputShapeSizeIndex = 0;
  auto outputshape_size = input_args[kOutputShapeSizeIndex];
  auto out_shape = GetShapeValue(primitive, outputshape_size);
  if (!IsDynamicRank(out_shape)) {
    if (out_shape.size() != kInpuSizes) {
      MS_EXCEPTION(ValueError) << "For '" << op_name
                               << "', the input 'orig_input_tensor_shape' tensor shape must = 4, but got "
                               << out_shape.size();
    }
    int64_t shape_m = 1;
    for (auto i = 0; i < SizeToLong(out_shape.size()); ++i) {
      if (out_shape[i] > 0) {
        shape_m *= static_cast<int64_t>(out_shape[i]);
      }
    }
    if (shape_m > max_length) {
      MS_EXCEPTION(ValueError) << "For '" << op_name
                               << "', the number of elements of output must be less than max length: " << max_length
                               << ", but got " << shape_m
                               << "! The shape of  output must be reduced or max_length must be increased";
    }
  }
  auto ret_shape = std::make_shared<abstract::Shape>(out_shape);
  return ret_shape;
}

TypePtr FractionalAvgPoolGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto orig_input_shape_dtype = input_args[kInputIndex0]->BuildType();
  auto backprop_dtype = input_args[kInputIndex1]->BuildType();
  auto row_seq_dtype = input_args[kInputIndex2]->BuildType();
  auto col_seq_dtype = input_args[kInputIndex3]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64, kInt32, kInt64};
  auto type = CheckAndConvertUtils::CheckTensorTypeValid("backprop", backprop_dtype, valid_types, op_name);
  const std::set<TypePtr> seq_valid_types = {kInt64};
  std::map<std::string, TypePtr> seq_types;
  (void)seq_types.emplace("orig_input_shape", orig_input_shape_dtype);
  (void)seq_types.emplace("row_seq", row_seq_dtype);
  (void)seq_types.emplace("col_seq", col_seq_dtype);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(seq_types, seq_valid_types, op_name);
  return type;
}
}  // namespace

MIND_API_OPERATOR_IMPL(FractionalAvgPoolGrad, BaseOperator);
AbstractBasePtr FractionalAvgPoolGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_type = FractionalAvgPoolGradInferType(primitive, input_args);
  auto infer_shape = FractionalAvgPoolGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

bool FractionalAvgPoolGrad::get_overlapping() const {
  auto value_ptr = GetAttr("overlapping");
  return GetValue<bool>(value_ptr);
}

REGISTER_PRIMITIVE_EVAL_IMPL(FractionalAvgPoolGrad, prim::kPrimFractionalAvgPoolGrad, FractionalAvgPoolGradInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore
