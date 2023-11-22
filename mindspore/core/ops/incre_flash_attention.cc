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
#include <set>
#include <string>
#include "abstract/ops/primitive_infer_map.h"
#include "ops/nn_ops.h"
#include "utils/check_convert_utils.h"
#include "ops/primitive_c.h"
#include "mindapi/src/helper.h"
#include "ops/incre_flash_attention.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kInputQueryBSHRank = 3;
constexpr size_t kInputQueryBNSDRank = 4;

ShapeValueDType GetDimension(const std::vector<ShapeValueDType> &dimensions, const std::string &op_name,
                             const std::string &input_name) {
  if (dimensions.empty()) {
    return abstract::Shape::kShapeDimAny;
  }
  ShapeValueDType baseValue = abstract::Shape::kShapeDimAny;
  for (const auto &item : dimensions) {
    if (item == abstract::Shape::kShapeDimAny || item == baseValue) {
      continue;
    }
    if (baseValue == abstract::Shape::kShapeDimAny && item > 0) {
      baseValue = item;
    } else {
      std::ostringstream buffer;
      for (const auto &dim : dimensions) {
        buffer << dim << ", ";
      }
      MS_LOG(EXCEPTION) << "For primitive[" << op_name << "], the " << input_name << " should not be equal -1 or equal"
                        << baseValue << " but got " << buffer.str();
    }
  }
  return baseValue;
}

// None indicates that the optional input is not passed
bool IsOptionalInputNone(const AbstractBasePtr &input) {
  MS_EXCEPTION_IF_NULL(input);
  return input->BuildType()->type_id() == kMetaTypeNone;
}

void CheckInputsShape(const AbstractBasePtr &input, const std::vector<ShapeValueDType> &expect_shape,
                      const std::string &op_name, const std::string &input_name, bool optional = false) {
  MS_EXCEPTION_IF_NULL(input);
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input->BuildShape())[kShape];
  if (optional && input_shape.empty()) {
    return;
  }
  if (input_shape != expect_shape) {
    MS_LOG(EXCEPTION) << op_name << ": The shape of input `" << input_name << "' must be -- " << expect_shape
                      << ", but got shape is " << input_shape;
  }
}

void ParamsValidCheck(const PrimitivePtr &primitive, const std::vector<int64_t> &query_shape,
                      const std::vector<int64_t> &key_shape) {
  auto op_name = primitive->name();
  auto Q_H = query_shape[2];
  auto KV_H = key_shape[2];
  auto N = GetValue<int64_t>(primitive->GetAttr("num_heads"));
  auto KV_N = GetValue<int64_t>(primitive->GetAttr("num_key_value_heads"));
  if (Q_H % N != 0) {
    MS_LOG(EXCEPTION) << op_name << ": 'hidden_size` must be divisible by `head_num`, but got " << Q_H << " and " << N;
  }
  if (KV_N != 0) {
    if (KV_H % KV_N != 0) {
      MS_LOG(EXCEPTION) << op_name << ": 'kv_hidden_size` must be divisible by `num_key_value_heads`, but got " << KV_H
                        << " and " << KV_N;
    }
    if (N % KV_N != 0) {
      MS_LOG(EXCEPTION) << op_name << ": 'num_heads` must be divisible by `num_key_value_heads`, but got " << N
                        << " and " << KV_N;
    }
  } else {
    if (KV_H % N != 0) {
      MS_LOG(EXCEPTION) << op_name << ": 'kv_hidden_size` must be divisible by `head_num`, but got " << KV_H << " and "
                        << N;
    }
  }
}

abstract::ShapePtr IncreFlashAttentionInferShapeBSH(const PrimitivePtr &primitive,
                                                    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kLessEqual, kIncreFlashAttentionInputsNum, op_name);
  std::vector<int64_t> query_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
    input_args[kIncreFlashAttentionInputQueryIndex]->BuildShape())[kShape];
  std::vector<int64_t> key_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
    input_args[kIncreFlashAttentionInputKeyIndex]->BuildShape())[kShape];
  std::vector<int64_t> value_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
    input_args[kIncreFlashAttentionInputValueIndex]->BuildShape())[kShape];

  if (IsDynamicRank(query_shape)) {
    query_shape = std::vector(kInputQueryBSHRank, abstract::Shape::kShapeDimAny);
  }
  if (IsDynamicRank(key_shape)) {
    key_shape = std::vector(kInputQueryBSHRank, abstract::Shape::kShapeDimAny);
  }
  if (IsDynamicRank(value_shape)) {
    value_shape = std::vector(kInputQueryBSHRank, abstract::Shape::kShapeDimAny);
  }

  if (!IsDynamicShape(query_shape) && !IsDynamicShape(key_shape) && !IsDynamicShape(value_shape)) {
    auto B = query_shape[0];
    auto Q_H = query_shape[2];
    auto S = key_shape[1];
    auto KV_H = key_shape[2];
    ParamsValidCheck(primitive, query_shape, key_shape);
    CheckInputsShape(input_args[kIncreFlashAttentionInputQueryIndex], {B, 1, Q_H}, op_name, "query");
    CheckInputsShape(input_args[kIncreFlashAttentionInputKeyIndex], {B, S, KV_H}, op_name, "key");
    CheckInputsShape(input_args[kIncreFlashAttentionInputValueIndex], {B, S, KV_H}, op_name, "value");
    std::vector<int64_t> padding_mask_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
      input_args[kIncreFlashAttentionInputPaddingMaskIndex]->BuildShape())[kShape];
    if (!padding_mask_shape.empty() && !IsDynamicRank(padding_mask_shape)) {
      CheckInputsShape(input_args[kIncreFlashAttentionInputPaddingMaskIndex], {B, 1, 1, S}, op_name, "padding_mask",
                       true);
    }
    std::vector<int64_t> atten_mask_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
      input_args[kIncreFlashAttentionInputAttnMaskIndex]->BuildShape())[kShape];
    if (!atten_mask_shape.empty() && !IsDynamicRank(atten_mask_shape)) {
      CheckInputsShape(input_args[kIncreFlashAttentionInputAttnMaskIndex], {B, 1, 1, S}, op_name, "padding_mask", true);
    }
  }

  ShapeVector attention_out_shape(kInputQueryBSHRank, abstract::Shape::kShapeDimAny);
  attention_out_shape[0] = GetDimension({query_shape[0], key_shape[0], value_shape[0]}, op_name, "B");
  attention_out_shape[1] = 1;
  attention_out_shape[2] = GetDimension({query_shape[2]}, op_name, "H");  // 2: h_index
  return std::make_shared<abstract::Shape>(attention_out_shape);
}

abstract::ShapePtr IncreFlashAttentionInferShapeBNSD(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kLessEqual, kIncreFlashAttentionInputsNum, op_name);
  std::vector<int64_t> query_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
    input_args[kIncreFlashAttentionInputQueryIndex]->BuildShape())[kShape];
  std::vector<int64_t> key_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
    input_args[kIncreFlashAttentionInputKeyIndex]->BuildShape())[kShape];
  std::vector<int64_t> value_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
    input_args[kIncreFlashAttentionInputValueIndex]->BuildShape())[kShape];

  if (IsDynamicRank(query_shape)) {
    query_shape = std::vector(kInputQueryBNSDRank, abstract::Shape::kShapeDimAny);
  }
  if (IsDynamicRank(key_shape)) {
    key_shape = std::vector(kInputQueryBNSDRank, abstract::Shape::kShapeDimAny);
  }
  if (IsDynamicRank(value_shape)) {
    value_shape = std::vector(kInputQueryBNSDRank, abstract::Shape::kShapeDimAny);
  }

  if (!IsDynamicShape(query_shape) && !IsDynamicShape(key_shape) && !IsDynamicShape(value_shape)) {
    auto B = query_shape[0];
    auto D = query_shape[3];
    auto S = key_shape[2];
    auto KV_N = key_shape[1];
    auto N = GetValue<int64_t>(primitive->GetAttr("num_heads"));
    auto KV_N_ATTR = GetValue<int64_t>(primitive->GetAttr("num_key_value_heads"));
    if (KV_N_ATTR != 0 && KV_N != KV_N_ATTR) {
      MS_LOG(EXCEPTION) << op_name << ": key and value 's shape[1] should be num_key_value_heads, but got: " << KV_N
                        << " and " << KV_N_ATTR;
    }
    CheckInputsShape(input_args[kIncreFlashAttentionInputQueryIndex], {B, N, 1, D}, op_name, "query");
    CheckInputsShape(input_args[kIncreFlashAttentionInputKeyIndex], {B, KV_N, S, D}, op_name, "key");
    CheckInputsShape(input_args[kIncreFlashAttentionInputValueIndex], {B, KV_N, S, D}, op_name, "value");
    std::vector<int64_t> padding_mask_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
      input_args[kIncreFlashAttentionInputPaddingMaskIndex]->BuildShape())[kShape];
    if (!padding_mask_shape.empty() && !IsDynamicRank(padding_mask_shape)) {
      CheckInputsShape(input_args[kIncreFlashAttentionInputPaddingMaskIndex], {B, 1, 1, S}, op_name, "padding_mask",
                       true);
    }
    std::vector<int64_t> atten_mask_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
      input_args[kIncreFlashAttentionInputAttnMaskIndex]->BuildShape())[kShape];
    if (!atten_mask_shape.empty() && !IsDynamicRank(atten_mask_shape)) {
      CheckInputsShape(input_args[kIncreFlashAttentionInputAttnMaskIndex], {B, 1, 1, S}, op_name, "attn_mask", true);
    }
  }

  ShapeVector attention_out_shape(kInputQueryBNSDRank, abstract::Shape::kShapeDimAny);
  attention_out_shape[0] = GetDimension({query_shape[0], key_shape[0], value_shape[0]}, op_name, "B");
  attention_out_shape[1] = GetDimension({query_shape[1]}, op_name, "N");
  attention_out_shape[2] = 1;                                                                           // 2: s_index
  attention_out_shape[3] = GetDimension({query_shape[3], key_shape[3], value_shape[3]}, op_name, "D");  // 3: d_index
  return std::make_shared<abstract::Shape>(attention_out_shape);
}

abstract::ShapePtr IncreFlashAttentionInferShape(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) {
  auto input_layout = GetValue<std::string>(primitive->GetAttr("input_layout"));
  if (input_layout == "BSH") {
    return IncreFlashAttentionInferShapeBSH(primitive, input_args);
  } else {
    return IncreFlashAttentionInferShapeBNSD(primitive, input_args);
  }
}

void CheckQuantParamType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = prim->name();
  std::map<std::string, TypePtr> dequant_types;
  const std::set<TypePtr> dequant_valid_types = {kUInt64};
  if (!IsOptionalInputNone(input_args[kIncreFlashAttentionInputDequantScale1])) {
    (void)dequant_types.emplace("dequant_scale1", input_args[kIncreFlashAttentionInputDequantScale1]->BuildType());
    (void)CheckAndConvertUtils::CheckTensorTypeSame(dequant_types, dequant_valid_types, op_name);
  }
  if (!IsOptionalInputNone(input_args[kIncreFlashAttentionInputDequantScale2])) {
    (void)dequant_types.emplace("dequant_scale2", input_args[kIncreFlashAttentionInputDequantScale2]->BuildType());
    (void)CheckAndConvertUtils::CheckTensorTypeSame(dequant_types, dequant_valid_types, op_name);
  }
  std::map<std::string, TypePtr> quant_types;
  const std::set<TypePtr> quant_valid_types = {kFloat};
  if (!IsOptionalInputNone(input_args[kIncreFlashAttentionInputQuantScale1])) {
    (void)quant_types.emplace("quant_scale1", input_args[kIncreFlashAttentionInputQuantScale1]->BuildType());
    (void)CheckAndConvertUtils::CheckTensorTypeSame(quant_types, quant_valid_types, op_name);
  }
  if (!IsOptionalInputNone(input_args[kIncreFlashAttentionInputQuantScale2])) {
    (void)quant_types.emplace("quant_scale2", input_args[kIncreFlashAttentionInputQuantScale2]->BuildType());
    (void)CheckAndConvertUtils::CheckTensorTypeSame(quant_types, quant_valid_types, op_name);
  }
  if (!IsOptionalInputNone(input_args[kIncreFlashAttentionInputQuantOffset2])) {
    (void)quant_types.emplace("quant_offset2", input_args[kIncreFlashAttentionInputQuantOffset2]->BuildType());
    (void)CheckAndConvertUtils::CheckTensorTypeSame(quant_types, quant_valid_types, op_name);
  }
}

TypePtr IncreFlashAttentionInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  CheckQuantParamType(prim, input_args);

  auto op_name = prim->name();
  std::map<std::string, TypePtr> mask_types;
  const std::set<TypePtr> mask_valid_types = {kFloat16, kFloat32};
  if (!IsOptionalInputNone(input_args[kIncreFlashAttentionInputPaddingMaskIndex])) {
    (void)mask_types.emplace("padding_mask", input_args[kIncreFlashAttentionInputPaddingMaskIndex]->BuildType());
    (void)CheckAndConvertUtils::CheckTensorTypeSame(mask_types, mask_valid_types, op_name);
  }
  if (!IsOptionalInputNone(input_args[kIncreFlashAttentionInputAttnMaskIndex])) {
    (void)mask_types.emplace("attn_mask", input_args[kIncreFlashAttentionInputAttnMaskIndex]->BuildType());
    (void)CheckAndConvertUtils::CheckTensorTypeSame(mask_types, mask_valid_types, op_name);
  }

  std::map<std::string, TypePtr> qkv_types;
  const std::set<TypePtr> qkv_valid_types = {kInt8, kFloat16, kFloat32};
  (void)qkv_types.emplace("query", input_args[kIncreFlashAttentionInputQueryIndex]->BuildType());
  (void)qkv_types.emplace("key", input_args[kIncreFlashAttentionInputKeyIndex]->BuildType());
  (void)qkv_types.emplace("value", input_args[kIncreFlashAttentionInputValueIndex]->BuildType());
  auto type = CheckAndConvertUtils::CheckTensorTypeSame(qkv_types, qkv_valid_types, op_name);
  return type;
}
}  // namespace

AbstractBasePtr IncreFlashAttentionInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  CheckAndConvertUtils::CheckInputArgs(input_args, kLessEqual, kIncreFlashAttentionInputsNum, primitive->name());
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
