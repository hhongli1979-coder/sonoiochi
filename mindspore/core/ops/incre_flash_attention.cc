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

#include "ops/incre_flash_attention.h"
#include "abstract/ops/primitive_infer_map.h"
#include "ops/nn_ops.h"
#include "utils/check_convert_utils.h"
#include "ops/primitive_c.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kInputQueryRank = 3;
enum IncreFlashAttentionInputIndex : size_t {
  kIncreFlashAttentionInputQueryIndex = 0,
  kIncreFlashAttentionInputKeyIndex,
  kIncreFlashAttentionInputValueIndex,
  kIncreFlashAttentionInputAttnMaskIndex,
  kIncreFlashAttentionInputsNum,
};
enum IncreFlashAttentionOutputIndex : size_t {
  kIncreFlashAttentionOutputAttentionOutIndex = 0,
  kIncreFlashAttentionOutputsNum,
};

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

abstract::TupleShapePtr IncreFlashAttentionInferShape(const PrimitivePtr &primitive,
                                                      const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kIncreFlashAttentionInputsNum, op_name);
  auto query_shape_map =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kIncreFlashAttentionInputQueryIndex]->BuildShape());
  auto query_shape = query_shape_map[kShape];
  if (query_shape.size() != kInputQueryRank) {
    MS_LOG(EXCEPTION) << op_name << ": The rank of 'query' must be " << kInputQueryRank << ", but got rank "
                      << query_shape.size();
  }
  auto B = query_shape[0];
  auto S = query_shape[1];
  auto H = query_shape[2];
  auto N = GetValue<int64_t>(primitive->GetAttr("num_heads"));
  if (H % N != 0) {
    MS_LOG(EXCEPTION) << op_name << ": 'hidden_size` must be divisible by `head_num`, but got " << H << " and " << N;
  }
  // TODO: 确认Key, Value, AttnMask和attention_out的shape
  CheckInputShape(input_args[kIncreFlashAttentionInputKeyIndex], {B, S, H}, op_name, "key");
  CheckInputShape(input_args[kIncreFlashAttentionInputValueIndex], {B, S, H}, op_name, "value");
  CheckInputShape(input_args[kIncreFlashAttentionInputAttnMaskIndex], {B, 1, S, S}, op_name, "attn_mask", true);

  abstract::BaseShapePtrList output_shape_ptr_list(kIncreFlashAttentionOutputsNum);
  ShapeVector attention_out_shape = {B, S, H};
  output_shape_ptr_list[kIncreFlashAttentionOutputAttentionOutIndex] =
    std::make_shared<abstract::Shape>(attention_out_shape);
  return std::make_shared<abstract::TupleShape>(output_shape_ptr_list);
}

TuplePtr IncreFlashAttentionInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = prim->name();
  std::map<std::string, TypePtr> types;
  // "x", "kernel_query", "kernel_key", "kernel_value", "gamma", " beta", "bias_query", "bias_key", "bias_value"
  (void)types.emplace("query", input_args[kIncreFlashAttentionInputQueryIndex]->BuildType());
  (void)types.emplace("key", input_args[kIncreFlashAttentionInputKeyIndex]->BuildType());
  (void)types.emplace("value", input_args[kIncreFlashAttentionInputValueIndex]->BuildType());
  (void)types.emplace("attn_mask", input_args[kIncreFlashAttentionInputAttnMaskIndex]->BuildType());
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  auto type = CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, op_name);
  TypePtrList output_type_ptr_list(kIncreFlashAttentionOutputsNum);
  output_type_ptr_list[kIncreFlashAttentionOutputAttentionOutIndex] = type;
  return std::make_shared<Tuple>(output_type_ptr_list);
}
}  // namespace

AbstractBasePtr IncreFlashAttentionInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kIncreFlashAttentionInputsNum, primitive->name());
  auto infer_shape = IncreFlashAttentionInferShape(primitive, input_args);
  auto infer_type = IncreFlashAttentionInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

MIND_API_OPERATOR_IMPL(IncreFlashAttention, BaseOperator);

// AG means auto generated
class MIND_API AGIncreFlashAttentionInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return IncreFlashAttentionInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return IncreFlashAttentionInferType(primitive, input_args);
  }
  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return IncreFlashAttentionInfer(engine, primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(IncreFlashAttention, prim::kPrimIncreFlashAttention, AGIncreFlashAttentionInfer,
                                 false);
}  // namespace ops
}  // namespace mindspore
