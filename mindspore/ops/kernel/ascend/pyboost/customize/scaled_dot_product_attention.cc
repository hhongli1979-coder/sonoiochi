/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/pyboost/customize/scaled_dot_product_attention.h"
#include <math.h>
#include <memory>
#include <functional>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "mindspore/core/include/utils/ms_context.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "kernel/ascend/pyboost/auto_generate/transpose_ext.h"
#include "kernel/ascend/pyboost/auto_generate/matmul_ext.h"
#include "kernel/ascend/pyboost/auto_generate/dropout_ext.h"
#include "kernel/ascend/pyboost/auto_generate/add.h"
#include "kernel/ascend/pyboost/auto_generate/mul.h"
#include "kernel/ascend/pyboost/auto_generate/ones.h"
#include "kernel/ascend/pyboost/auto_generate/zeros.h"
#include "kernel/ascend/pyboost/auto_generate/softmax.h"
#include "kernel/ascend/pyboost/auto_generate/tril_ext.h"
#include "kernel/ascend/pyboost/auto_generate/masked_fill.h"
#include "kernel/ascend/pyboost/auto_generate/logical_not.h"
#include "kernel/ascend/pyboost/auto_generate/flash_attention_score.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
constexpr int64_t kBLimit = 65536;
constexpr int64_t kNLimit = 2048;
constexpr int64_t kDLimit = 512;
constexpr int64_t kAttnMaskLimit = 2048;
constexpr int64_t kTokenMax = 2147483647;
constexpr int64_t LeftUpCausal = 2;
constexpr int64_t kInputDim4 = 4;

std::optional<BaseTensorPtr> GetRealAttnMask(const string &device_name,
                                             const std::optional<BaseTensorPtr> &attn_mask_tensor, bool is_causal) {
  if (!attn_mask_tensor.has_value() && !is_causal) {
    return std::nullopt;
  }
  if (is_causal) {
    const auto &ones = CREATE_PYBOOST_OP(Ones, device_name);
    const auto &tril = CREATE_PYBOOST_OP(TrilExt, device_name);
    auto mask_shape = ops::ConvertShapeVectorToValueTuple({kAttnMaskLimit, kAttnMaskLimit});
    auto attn_mask =
      tril->Call(ones->Call(mask_shape, std::make_shared<Int64Imm>(static_cast<int64_t>(kNumberTypeBool))),
                 std::make_shared<Int64Imm>(1));
    return std::make_optional(attn_mask);
  }
  const auto &logical_not = CREATE_PYBOOST_OP(LogicalNot, device_name);
  auto attn_mask = logical_not->Call(attn_mask_tensor.value());
  return std::make_optional(attn_mask);
}

void ScaledDotProductAttentionImplByFAS(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &query_tensor,
                                        const BaseTensorPtr &key_tensor, const BaseTensorPtr &value_tensor,
                                        const std::optional<BaseTensorPtr> &attn_mask_tensor,
                                        const FP32ImmPtr &dropout_p, const BoolImmPtr &is_causal,
                                        const std::optional<FP32ImmPtr> &scale) {
  const auto &device_name = op->device_context()->device_context_key_.device_name_;
  const auto &query_shape = query_tensor->shape();
  auto head_num = std::make_shared<Int64Imm>(query_shape[1]);
  auto is_causal_imm = GetValue<bool>(is_causal);
  auto attn_mask = GetRealAttnMask(device_name, attn_mask_tensor, is_causal);
  auto dropout_p_imm = GetValue<float>(dropout_p);
  std::optional<BaseTensorPtr> dropout_mask = std::nullopt;
  if (dropout_p_imm > 0.0) {
    const auto &dropout = CREATE_PYBOOST_OP(DropoutExt, device_name);
    auto seed = std::make_shared<tensor::BaseTensor>(0);
    auto offset = std::make_shared<tensor::BaseTensor>(1);
    dropout_mask = std::make_optional(std::get<1>(dropout->Call(query_tensor, dropout_p, seed, offset)));
  }
  auto keep_prob = std::make_shared<FP32Imm>(1.0 - dropout_p_imm);
  auto scale_factor =
    scale.has_value() ? scale.value() : std::make_shared<FP32Imm>(1.0 / std::sqrt(query_shape.back()));
  auto pre_tokens = std::make_shared<Int64Imm>(kTokenMax);
  auto next_tokens = std::make_shared<Int64Imm>(is_causal_imm ? 0 : kTokenMax);
  // FAS support input_layout_modes = {"BSH", "BNSD", "SBH", "BSND", "TND"};
  auto input_layout = std::make_shared<Int64Imm>(1);  // input_layout: BNSD
  auto sparse_mode = std::make_shared<Int64Imm>(is_causal_imm ? LeftUpCausal : 0);

  const auto &FAS = CREATE_PYBOOST_OP(FlashAttentionScore, device_name);
  auto outputs = FAS->Call(query_tensor, key_tensor, value_tensor, std::nullopt, dropout_mask, std::nullopt, attn_mask,
                           std::nullopt, std::nullopt, std::nullopt, head_num, keep_prob, scale_factor, pre_tokens,
                           next_tokens, std::make_shared<Int64Imm>(0), input_layout, sparse_mode);
  op->set_outputs({std::get<0>(outputs)});
}

void ScaledDotProductAttentionImplByMath(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &query_tensor,
                                         const BaseTensorPtr &key_tensor, const BaseTensorPtr &value_tensor,
                                         const std::optional<BaseTensorPtr> &attn_mask_tensor,
                                         const FP32ImmPtr &dropout_p, const BoolImmPtr &is_causal,
                                         const std::optional<FP32ImmPtr> &scale) {
  MS_LOG(DEBUG) << "Call ScaledDotProductAttentionImplByMath start";
  // init ops
  const auto &device_name = op->device_context()->device_context_key_.device_name_;
  const auto &ones = CREATE_PYBOOST_OP(Ones, device_name);
  const auto &zeros = CREATE_PYBOOST_OP(Zeros, device_name);
  const auto &tril = CREATE_PYBOOST_OP(TrilExt, device_name);
  const auto &transpose = CREATE_PYBOOST_OP(TransposeExt, device_name);
  const auto &matmul_1 = CREATE_PYBOOST_OP(MatMulExt, device_name);
  const auto &add = CREATE_PYBOOST_OP(Add, device_name);
  const auto &mul = CREATE_PYBOOST_OP(Mul, device_name);
  const auto &matmul_2 = CREATE_PYBOOST_OP(MatMulExt, device_name);
  const auto &softmax = CREATE_PYBOOST_OP(Softmax, device_name);
  const auto &masked_fill = CREATE_PYBOOST_OP(MaskedFill, device_name);
  const auto &logical_not = CREATE_PYBOOST_OP(LogicalNot, device_name);
  const auto &dropout = CREATE_PYBOOST_OP(DropoutExt, device_name);

  const auto &query_shape = query_tensor->shape();
  const auto &key_shape = key_tensor->shape();
  auto is_causal_imm = GetValue<bool>(is_causal);
  auto L = query_shape[query_shape.size() - kIndex2];
  auto S = key_shape[key_shape.size() - kIndex2];
  auto mask_shape = ops::ConvertShapeVectorToValueTuple({L, S});
  auto scale_factor =
    scale.has_value() ? scale.value() : std::make_shared<FP32Imm>(1.0 / std::sqrt(query_shape.back()));
  auto scale_tensor = std::make_shared<tensor::BaseTensor>(scale_factor->value());
  auto attn_weight = matmul_1->Call(
    query_tensor,
    mul->Call(transpose->Call(key_tensor, std::make_shared<Int64Imm>(-kIndex2), std::make_shared<Int64Imm>(-kIndex1)),
              scale_tensor));

  bool need_cal_attn_mask = is_causal_imm || attn_mask_tensor.has_value();
  if (need_cal_attn_mask) {
    BaseTensorPtr attn_mask = nullptr;
    BaseTensorPtr temp_mask = nullptr;
    if (is_causal_imm) {
      temp_mask = tril->Call(ones->Call(mask_shape, std::make_shared<Int64Imm>(static_cast<int64_t>(kNumberTypeBool))),
                             std::make_shared<Int64Imm>(0));
    } else {
      temp_mask = attn_mask_tensor.value();
    }
    if (temp_mask->data_type() == kNumberTypeBool) {
      auto attn_bias = zeros->Call(mask_shape, std::make_shared<Int64Imm>(query_tensor->data_type_c()));
      auto mask_tensor = logical_not->Call(temp_mask);
      auto inf_tensor = std::make_shared<tensor::BaseTensor>(-std::numeric_limits<float>::infinity());
      attn_mask = masked_fill->Call(attn_bias, mask_tensor, inf_tensor);
    } else {
      attn_mask = temp_mask;
    }
    attn_weight = add->Call(attn_weight, attn_mask);
  }

  ShapeVector softmax_dim{-1};
  auto weight_softmax = softmax->Call(attn_weight, ops::ConvertShapeVectorToValueTuple(softmax_dim));
  auto sdpa_out = matmul_2->Call(weight_softmax, value_tensor);
  std::vector<tensor::BaseTensorPtr> sdpa_outputs{};
  auto dropout_p_imm = GetValue<float>(dropout_p);
  if (dropout_p_imm > 0.0) {
    auto seed = std::make_shared<tensor::BaseTensor>(0);
    auto offset = std::make_shared<tensor::BaseTensor>(1);
    auto sdpa_dropout = std::get<0>(dropout->Call(sdpa_out, dropout_p, seed, offset));
    (void)sdpa_outputs.emplace_back(sdpa_dropout);
    op->set_outputs(sdpa_outputs);
    MS_LOG(DEBUG) << "scaled_dot_product_attention Launch end";
    return;
  }
  (void)sdpa_outputs.emplace_back(sdpa_out);
  op->set_outputs(sdpa_outputs);
  MS_LOG(DEBUG) << "scaled_dot_product_attention Launch end";
  return;
}
}  // namespace

void ScaledDotProductAttentionAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &query_tensor,
                                              const BaseTensorPtr &key_tensor, const BaseTensorPtr &value_tensor,
                                              const std::optional<BaseTensorPtr> &attn_mask_tensor,
                                              const FP32ImmPtr &dropout_p, const BoolImmPtr &is_causal,
                                              const std::optional<FP32ImmPtr> &scale) {
  MS_LOG(DEBUG) << "Call start";
  // Convert ValuePtr to c++ scalar
  OpRunner::InferOpOutput(op, query_tensor, key_tensor, value_tensor, attn_mask_tensor, dropout_p, is_causal, scale);

  auto ms_context = MsContext::GetInstance();
  const auto &soc_version = ms_context->ascend_soc_version();
  const auto &query_shape = query_tensor->shape();
  const auto &key_shape = key_tensor->shape();
  const auto &value_shape = value_tensor->shape();

  if ((query_shape.size() == kInputDim4 && key_shape.size() == kInputDim4 && value_shape.size() == kInputDim4) &&
      ((attn_mask_tensor.has_value() && attn_mask_tensor.value()->data_type() == kNumberTypeBool) ||
       !attn_mask_tensor.has_value()) && query_shape[1] <= kNLimit &&
       query_shape[3] <= kDLimit && key_shape[1] <= kNLimit && query_shape[1] % key_shape[1] == 0 &&
       query_shape[1] / key_shape[1] > 0 && (soc_version == "ascend910b" || soc_version == "ascend910c")) {
    ScaledDotProductAttentionImplByFAS(op, query_tensor, key_tensor, value_tensor, attn_mask_tensor, dropout_p,
                                       is_causal, scale);
  } else {
    ScaledDotProductAttentionImplByMath(op, query_tensor, key_tensor, value_tensor, attn_mask_tensor, dropout_p,
                                        is_causal, scale);
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
