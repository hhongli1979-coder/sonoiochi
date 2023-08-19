/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/flash_attention_score.h"

#include "abstract/ops/primitive_infer_map.h"
#include "ops/nn_ops.h"
#include "utils/check_convert_utils.h"
#include "ops/primitive_c.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kFloat16TilingSize = 16;
constexpr size_t kFloat32TilingSize = 8;

void CheckInputShape(const AbstractBasePtr &input, const std::vector<ShapeValueDType> &expect_shape,
                     const std::string &op_name, const std::string &input_name, bool optional = false) {
  MS_EXCEPTION_IF_NULL(input);
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input->BuildShape())[kShape];
  if (optional && input_shape.empty()) {
    return;
  }
  if (input_shape != expect_shape) {
    MS_LOG(EXCEPTION) << op_name << ": The shape of input `" << input_name << "' must be " << expect_shape
                      << ", but got shape is " << input_shape;
  }
}

abstract::TupleShapePtr FlashAttentionScoreInferShape(const PrimitivePtr &primitive,
                                                      const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kFlashAttentionScoreInputsNum, op_name);
  auto query_shape_map =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kFlashAttentionScoreInputQueryIndex]->BuildShape());

  // TODO(liuluobin): Implement code logic for verification
  auto query_shape = query_shape_map[kShape];
  auto B = query_shape[0];
  auto S = query_shape[1];
  auto H = query_shape[2];
  auto N = GetValue<int64_t>(primitive->GetAttr("head_num"));
  if (H % N != 0) {
    MS_LOG(EXCEPTION) << op_name << ": 'hidden_size` must be divisible by `head_num`, but got " << H << " and " << N;
  }
  auto D = H / N;
  CheckInputShape(input_args[kFlashAttentionScoreInputKeyIndex], {B, S, H}, op_name, "key");
  CheckInputShape(input_args[kFlashAttentionScoreInputValueIndex], {B, S, H}, op_name, "value");
  CheckInputShape(input_args[kFlashAttentionScoreInputAttnMaskIndex], {B, 1, S, S}, op_name, "attn_mask", true);
  CheckInputShape(input_args[kFlashAttentionScoreInputDropMaskIndex], {B, N, S, S / 8}, op_name, "drop_mask", true);
  CheckInputShape(input_args[kFlashAttentionScoreInputRealShiftIndex], {B, N, S, D}, op_name, "real_shift", true);
  CheckInputShape(input_args[kFlashAttentionScoreInputPaddingMaskIndex], {B, N, S, S}, op_name, "padding_mask", true);

  auto dtype = input_args[kInputIndex0]->BuildType();
  int64_t tilling_dim;
  if (CheckAndConvertUtils::CheckTensorTypeValid("compute_dtype", dtype, {kFloat16}, op_name)) {
    tilling_dim = kFloat16TilingSize;
  } else if (CheckAndConvertUtils::CheckTensorTypeValid("compute_dtype", dtype, {kFloat32}, op_name)) {
    tilling_dim = kFloat32TilingSize;
  } else {
    MS_LOG(EXCEPTION) << op_name << ": Dtype of input must be either float16 or float32, but got " << dtype->ToString();
  }
  abstract::BaseShapePtrList output_shape_ptr_list(kFlashAttentionScoreOutputsNum);
  ShapeVector attention_out_shape = {B, S, H};
  output_shape_ptr_list[kFlashAttentionScoreOutputAttentionOutIndex] =
    std::make_shared<abstract::Shape>(attention_out_shape);
  ShapeVector softmax_max_shape = {B, N, S, tilling_dim};
  output_shape_ptr_list[kFlashAttentionScoreOutputSoftmaxMaxIndex] =
    std::make_shared<abstract::Shape>(softmax_max_shape);
  ShapeVector softmax_sum_shape = {B, N, S, tilling_dim};
  output_shape_ptr_list[kFlashAttentionScoreOutputSoftmaxSumIndex] =
    std::make_shared<abstract::Shape>(softmax_sum_shape);
  ShapeVector softmax_out_shape = {B, N, S, S};
  output_shape_ptr_list[kFlashAttentionScoreOutputSoftmaxOutIndex] =
    std::make_shared<abstract::Shape>(softmax_out_shape);
  return std::make_shared<abstract::TupleShape>(output_shape_ptr_list);
}

TuplePtr FlashAttentionScoreInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  const std::set valid_types = {kFloat16, kFloat32};
  auto op_name = prim->name();
  std::map<std::string, TypePtr> types;
  // "x", "kernel_query", "kernel_key", "kernel_value", "gamma", " beta", "bias_query", "bias_key", "bias_value"
  (void)types.emplace("query", input_args[kFlashAttentionScoreInputQueryIndex]->BuildType());
  (void)types.emplace("key", input_args[kFlashAttentionScoreInputKeyIndex]->BuildType());
  (void)types.emplace("value", input_args[kFlashAttentionScoreInputValueIndex]->BuildType());
  (void)types.emplace("attn_mask", input_args[kFlashAttentionScoreInputAttnMaskIndex]->BuildType());
  (void)types.emplace("real_shift", input_args[kFlashAttentionScoreInputRealShiftIndex]->BuildType());
  (void)types.emplace("padding_mask", input_args[kFlashAttentionScoreInputPaddingMaskIndex]->BuildType());
  auto type = CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, op_name);
  auto drop_mask_type = input_args[kFlashAttentionScoreInputDropMaskIndex]->BuildType();
  CheckAndConvertUtils::CheckTensorTypeValid("drop_mask", drop_mask_type, {kUInt8}, op_name);
  TypePtrList output_type_ptr_list(kFlashAttentionScoreOutputsNum);
  output_type_ptr_list[kFlashAttentionScoreOutputAttentionOutIndex] = type;
  output_type_ptr_list[kFlashAttentionScoreOutputSoftmaxMaxIndex] = kFloat32;
  output_type_ptr_list[kFlashAttentionScoreOutputSoftmaxSumIndex] = kFloat32;
  output_type_ptr_list[kFlashAttentionScoreOutputSoftmaxOutIndex] = type;
  return std::make_shared<Tuple>(output_type_ptr_list);
}
}  // namespace

AbstractBasePtr FlashAttentionScoreInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kFlashAttentionScoreInputsNum, primitive->name());
  auto infer_shape = FlashAttentionScoreInferShape(primitive, input_args);
  auto infer_type = FlashAttentionScoreInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

MIND_API_OPERATOR_IMPL(FlashAttentionScore, BaseOperator);

// AG means auto generated
class MIND_API AGFlashAttentionScoreInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return FlashAttentionScoreInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return FlashAttentionScoreInferType(primitive, input_args);
  }
  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return FlashAttentionScoreInfer(engine, primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(FlashAttentionScore, prim::kPrimFlashAttentionScore, AGFlashAttentionScoreInfer,
                                 false);
}  // namespace ops
}  // namespace mindspore