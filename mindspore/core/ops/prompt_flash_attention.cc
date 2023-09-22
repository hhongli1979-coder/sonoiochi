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
#include "ops/prompt_flash_attention.h"
#include "abstract/ops/primitive_infer_map.h"
#include "ops/nn_ops.h"
#include "utils/check_convert_utils.h"
#include "ops/primitive_c.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kInputQueryBSHRank = 3;
constexpr size_t kInputQueryBNSDRank = 4;
enum PromptFlashAttentionInputIndex : size_t {
  kPromptFlashAttentionInputQueryIndex = 0,
  kPromptFlashAttentionInputKeyIndex,
  kPromptFlashAttentionInputValueIndex,
  kPromptFlashAttentionInputAttnMaskIndex,
  kPromptFlashAttentionInputPaddingMaskIndex,
  kPromptFlashAttentionInputActualSeqLengthsIndex,
  kPromptFlashAttentionInputsNum,
};
enum PromptFlashAttentionOutputIndex : size_t {
  kPromptFlashAttentionOutputAttentionOutIndex = 0,
  kPromptFlashAttentionOutputsNum,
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

abstract::TupleShapePtr GetOutShapeBSH(const string &op_name, const std::vector<int64_t> &query_shape,
                                       const std::vector<int64_t> &k_shape, int64_t num_heads,
                                       const std::vector<AbstractBasePtr> &input_args) {
  auto B = query_shape[0];
  auto Q_S = query_shape[1];
  auto H = query_shape[2];
  auto KV_S = k_shape[1];
  auto N = num_heads;
  if (N == 0 || H % N != 0) {
    MS_LOG(EXCEPTION) << op_name << ": 'hidden_size` must be divisible by `head_num`, but got " << H << " and " << N;
  }
  CheckInputShape(input_args[kPromptFlashAttentionInputKeyIndex], {B, KV_S, H}, op_name, "key");
  CheckInputShape(input_args[kPromptFlashAttentionInputValueIndex], {B, KV_S, H}, op_name, "value");

  ShapeVector attention_out_shape = {B, Q_S, H};
  abstract::BaseShapePtrList output_shape_ptr_list(kPromptFlashAttentionOutputsNum);
  output_shape_ptr_list[kPromptFlashAttentionOutputAttentionOutIndex] =
    std::make_shared<abstract::Shape>(attention_out_shape);
  return std::make_shared<abstract::TupleShape>(output_shape_ptr_list);
}

abstract::TupleShapePtr GetOutShapeBNSD(const string &op_name, const std::vector<int64_t> &query_shape,
                                        const std::vector<int64_t> &k_shape, int64_t num_heads,
                                        const std::vector<AbstractBasePtr> &input_args) {
  auto B = query_shape[0];
  auto N = query_shape[1];
  auto Q_S = query_shape[2];
  auto D = query_shape[3];
  auto KV_S = k_shape[2];
  if (N != num_heads) {
    MS_LOG(EXCEPTION) << op_name << ": 'num_heads` must be equal `N`, but got " << num_heads << " and " << N;
  }
  CheckInputShape(input_args[kPromptFlashAttentionInputKeyIndex], {B, N, KV_S, D}, op_name, "key");
  CheckInputShape(input_args[kPromptFlashAttentionInputValueIndex], {B, N, KV_S, D}, op_name, "value");

  ShapeVector attention_out_shape = {B, N, Q_S, D};
  abstract::BaseShapePtrList output_shape_ptr_list(kPromptFlashAttentionOutputsNum);
  output_shape_ptr_list[kPromptFlashAttentionOutputAttentionOutIndex] =
    std::make_shared<abstract::Shape>(attention_out_shape);
  return std::make_shared<abstract::TupleShape>(output_shape_ptr_list);
}

abstract::TupleShapePtr PromptFlashAttentionInferShape(const PrimitivePtr &primitive,
                                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kPromptFlashAttentionInputsNum, op_name);
  auto query_shape_map =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kPromptFlashAttentionInputQueryIndex]->BuildShape());
  auto query_shape = query_shape_map[kShape];
  if (query_shape.size() != kInputQueryBSHRank && query_shape.size() != kInputQueryBNSDRank) {
    MS_LOG(EXCEPTION) << op_name << ": The rank of 'query' must be " << kInputQueryBSHRank << ", or "
                      << kInputQueryBNSDRank << ", but got rank " << query_shape.size();
  }

  auto k_shape_map =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kPromptFlashAttentionInputKeyIndex]->BuildShape());
  auto k_shape = k_shape_map[kShape];
  if (k_shape.size() != query_shape.size()) {
    MS_LOG(EXCEPTION) << op_name << ": The 'query' and 'k' must have same rank, but got rank of 'query' "
                      << query_shape.size() << " and rank of 'k' " << k_shape.size();
  }

  auto input_layout = GetValue<string>(primitive->GetAttr("input_layout"));
  auto num_heads = GetValue<int64_t>(primitive->GetAttr("num_heads"));
  if (input_layout == "BSH") {
    return GetOutShapeBSH(op_name, query_shape, k_shape, num_heads, input_args);
  } else if (input_layout == "BNSD") {
    return GetOutShapeBNSD(op_name, query_shape, k_shape, num_heads, input_args);
  } else {
    abstract::BaseShapePtrList output_shape_ptr_list(kPromptFlashAttentionOutputsNum);
    return std::make_shared<abstract::TupleShape>(output_shape_ptr_list);
  }
}

TuplePtr PromptFlashAttentionInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = prim->name();
  std::map<std::string, TypePtr> types;
  // "x", "kernel_query", "kernel_key", "kernel_value", "gamma", " beta", "bias_query", "bias_key", "bias_value"
  (void)types.emplace("query", input_args[kPromptFlashAttentionInputQueryIndex]->BuildType());
  (void)types.emplace("key", input_args[kPromptFlashAttentionInputKeyIndex]->BuildType());
  (void)types.emplace("value", input_args[kPromptFlashAttentionInputValueIndex]->BuildType());
  (void)types.emplace("attn_mask", input_args[kPromptFlashAttentionInputAttnMaskIndex]->BuildType());
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  auto type = CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, op_name);
  TypePtrList output_type_ptr_list(kPromptFlashAttentionOutputsNum);
  output_type_ptr_list[kPromptFlashAttentionOutputAttentionOutIndex] = type;
  return std::make_shared<Tuple>(output_type_ptr_list);
}
}  // namespace

AbstractBasePtr PromptFlashAttentionInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kPromptFlashAttentionInputsNum, primitive->name());
  auto infer_shape = PromptFlashAttentionInferShape(primitive, input_args);
  auto infer_type = PromptFlashAttentionInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

MIND_API_OPERATOR_IMPL(PromptFlashAttention, BaseOperator);

// AG means auto generated
class MIND_API AGPromptFlashAttentionInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return PromptFlashAttentionInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return PromptFlashAttentionInferType(primitive, input_args);
  }
  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return PromptFlashAttentionInfer(engine, primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(PromptFlashAttention, prim::kPrimPromptFlashAttention, AGPromptFlashAttentionInfer,
                                 false);
}  // namespace ops
}  // namespace mindspore
