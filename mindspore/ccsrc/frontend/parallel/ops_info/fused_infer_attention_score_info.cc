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
#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "frontend/parallel/ops_info/fused_infer_attention_score_info.h"
#include "ir/value.h"
#include "frontend/parallel/auto_parallel/graph_costmodel.h"
#include "frontend/parallel/device_manager.h"
#include "frontend/parallel/device_matrix.h"
#include "frontend/parallel/dynamic_creator.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "mindspore/core/ops/ops_func_impl/fused_infer_attention_score.h"
#include "mindspore/core/ops/array_ops.h"

namespace mindspore {
namespace parallel {
namespace {
constexpr size_t kInputQueryBatchDimBSH = 0;
constexpr size_t kInputQuerySeqDimBSH = 1;
constexpr size_t kInputQueryHiddenDimBSH = 2;
constexpr size_t kInputQueryBatchDimBNSD = 0;
constexpr size_t kInputQueryNDimBNSD = 1;
constexpr size_t kInputQuerySeqDimBNSD = 2;
constexpr size_t kInputQueryHiddenDimBNSD = 3;
constexpr char kAttrHeadNum[] = "num_heads";
constexpr char kAttrKVHeadNum[] = "num_key_value_heads";
constexpr char kAttrInputLayout[] = "input_layout";
constexpr size_t rank_2 = 2;
constexpr size_t rank_3 = 3;
}  // namespace

bool FusedInferAttentionScoreInfo::CheckStrategy(int64_t strategy, int64_t true_value, const std::string &dim_name,
                                                 const std::string &input_name) {
  if (strategy != true_value) {
    MS_LOG(ERROR) << "For " << name_ << ": The " << dim_name << " of input " << input_name << " should be "
                  << true_value << ", but got strategy: " << strategy;
    return false;
  }
  return true;
}

void FusedInferAttentionScoreInfo::SetOptinalInputs() {
  optinal_inputs.resize(ops::kFusedInferAttentionScoreInputsNum, true);
  size_t valid_input_index = 0;
  for (size_t index = 0; index < input_value_.size(); index++) {
    auto optinal_input_ptr = input_value_[index];
    if (optinal_input_ptr == nullptr) {
      if (index == ops::kFusedInferAttentionScoreInputAttnMaskIndex && valid_input_index < inputs_shape_.size()) {
        atten_mask_rank = inputs_shape_[valid_input_index].size();
      }
      if (index == ops::kFusedInferAttentionScoreInputPseShiftIndex && valid_input_index < inputs_shape_.size()) {
        padding_mask_rank = inputs_shape_[valid_input_index].size();
      }
      valid_input_index++;
    } else {
      if (optinal_input_ptr->isa<None>()) {
        optinal_inputs[index] = False;
      }
    }
  }
  if (atten_mask_rank == rank_2) {
    optinal_tensor_map[ops::kFusedInferAttentionScoreInputAttnMaskIndex] = {-1, -1};
    optinal_op_strategies[ops::kFusedInferAttentionScoreInputAttnMaskIndex] = {0, 0};
  }
  if (atten_mask_rank == rank_3) {
    optinal_tensor_map[ops::kFusedInferAttentionScoreInputAttnMaskIndex] = {1, -1, -1};
    optinal_op_strategies[ops::kFusedInferAttentionScoreInputAttnMaskIndex] = {1, 0, 0};
  }
  if (padding_mask_rank == rank_2) {
    optinal_tensor_map[ops::kFusedInferAttentionScoreInputPseShiftIndex] = {-1, -1};
    optinal_op_strategies[ops::kFusedInferAttentionScoreInputPseShiftIndex] = {0, 0};
  }
  if (padding_mask_rank == rank_3) {
    optinal_tensor_map[ops::kFusedInferAttentionScoreInputPseShiftIndex] = {1, -1, -1};
    optinal_op_strategies[ops::kFusedInferAttentionScoreInputPseShiftIndex] = {1, 0, 0};
  }
}

void FusedInferAttentionScoreInfo::GenerateExpectStrategies() {
  expect_strategies = {{}, {}, {}, {dp_, 1, 1, 1}, {dp_, 1, 1, 1}, {dp_}, {dp_}, {}, {}, {}, {}, {}, {}, {}, {}};
  if (atten_mask_rank == rank_2) {
    expect_strategies[ops::kFusedInferAttentionScoreInputAttnMaskIndex] = {1, 1};
  }
  if (atten_mask_rank == rank_3) {
    expect_strategies[ops::kFusedInferAttentionScoreInputAttnMaskIndex] = {dp_, 1, 1};
  }
  if (padding_mask_rank == rank_2) {
    expect_strategies[ops::kFusedInferAttentionScoreInputPseShiftIndex] = {1, 1};
  }
  if (padding_mask_rank == rank_3) {
    expect_strategies[ops::kFusedInferAttentionScoreInputPseShiftIndex] = {dp_, 1, 1};
  }
}

Status FusedInferAttentionScoreInfo::GetAttrs() {
  head_num_ = GetIntAttr(kAttrHeadNum);
  kv_head_num = GetIntAttr(kAttrKVHeadNum);
  input_layout_ = GetStringAttr(kAttrInputLayout);
  SetOptinalInputs();
  return SUCCESS;
}

Status FusedInferAttentionScoreInfo::CheckStrategy(const StrategyPtr &strategy) {
  if (CheckStrategyValue(strategy, inputs_shape_) != SUCCESS) {
    return FAILED;
  }
  auto strategies = strategy->GetInputDim();
  auto query_strategy = strategies[ops::kFusedInferAttentionScoreInputQueryIndex];
  auto key_strategy = strategies[ops::kFusedInferAttentionScoreInputKeyIndex];
  auto value_strategy = strategies[ops::kFusedInferAttentionScoreInputValueIndex];

  if (query_strategy != key_strategy || query_strategy != value_strategy) {
    MS_LOG(ERROR) << "For " << name_ << " : The in_strategy among 'query' 'key' and 'value' must be same.";
    return FAILED;
  }

  if (input_layout_ == "BSH") {
    if (!CheckStrategy(query_strategy[kInputQuerySeqDimBSH], 1, "S-Dimention", "query")) {
      return FAILED;
    }
    if (head_num_ % query_strategy[kInputQueryHiddenDimBSH] != 0) {
      MS_LOG(ERROR) << "For " << name_ << ": head_num % query_strategy[2] must be 0, but got " << head_num_
                    << "(head_num) and " << query_strategy[kInputQueryHiddenDimBSH] << "(query_strategy[2])";
      return FAILED;
    }
    dp_ = query_strategy[kInputQueryBatchDimBSH];
    mp_ = query_strategy[kInputQueryHiddenDimBSH];
  } else if (input_layout_ == "BNSD") {
    if (!CheckStrategy(query_strategy[kInputQuerySeqDimBNSD], 1, "S-Dimention", "query") ||
        !CheckStrategy(query_strategy[kInputQueryHiddenDimBNSD], 1, "D-Dimention", "query")) {
      return FAILED;
    }
    dp_ = query_strategy[kInputQueryBatchDimBNSD];
    mp_ = query_strategy[kInputQueryNDimBNSD];
  } else {
    MS_LOG(ERROR) << "For" << name_ << ": The input layout" << input_layout_ << "is not supported.";
    return FAILED;
  }
  if (optinal_inputs.empty()) {
    SetOptinalInputs();
  }

  GenerateExpectStrategies();
  size_t s_index = ops::kFusedInferAttentionScoreInputPseShiftIndex;
  for (size_t index = s_index; index < optinal_inputs.size(); index++) {
    if (optinal_inputs[index]) {
      Shape expect_strategy = expect_strategies[index];
      auto actual_strategy = strategies[s_index++];
      if (expect_strategy != actual_strategy) {
        MS_LOG(ERROR) << "For" << name_ << ": The in_strategy for " << index << " must be " << expect_strategy
                      << ", but got " << actual_strategy;
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

Status FusedInferAttentionScoreInfo::InferDevMatrixShape() {
  dev_matrix_shape_ = {dp_, mp_};
  return SUCCESS;
}

Status FusedInferAttentionScoreInfo::InferTensorMap() {
  if (optinal_inputs.empty()) {
    SetOptinalInputs();
  }
  if (input_layout_ == "BSH") {
    (void)inputs_tensor_map_.emplace_back(Shape{1, -1, 0});  // query
    (void)inputs_tensor_map_.emplace_back(Shape{1, -1, 0});  // key
    (void)inputs_tensor_map_.emplace_back(Shape{1, -1, 0});  // value
    outputs_tensor_map_.push_back({1, -1, 0});               // attention_out
  } else if (input_layout_ == "BNSD") {
    (void)inputs_tensor_map_.emplace_back(Shape{1, 0, -1, -1});  // query
    (void)inputs_tensor_map_.emplace_back(Shape{1, 0, -1, -1});  // key
    (void)inputs_tensor_map_.emplace_back(Shape{1, 0, -1, -1});  // value
    outputs_tensor_map_.push_back({1, 0, -1, -1});               // attention_out
  } else {
    MS_LOG(ERROR) << "For" << name_ << ": The input layout" << input_layout_ << "is not supported.";
    return FAILED;
  }
  for (auto index = static_cast<size_t>(ops::kFusedInferAttentionScoreInputPseShiftIndex);
       index < optinal_inputs.size(); index++) {
    if (optinal_inputs[index]) {
      (void)inputs_tensor_map_.emplace_back(optinal_tensor_map[index]);
    }
  }
  return SUCCESS;
}

std::vector<StrategyPtr> FusedInferAttentionScoreInfo::GenerateOpStrategies(int64_t stage_id) {
  if (optinal_inputs.empty()) {
    SetOptinalInputs();
  }
  Shapes splitable_inputs;
  if (input_layout_ == "BSH") {
    Shape splitable_query{1, 0, 2};
    Shape splitable_key{1, 0, 2};
    Shape splitable_value{1, 0, 2};
    splitable_inputs = {splitable_query, splitable_key, splitable_value};
  } else if (input_layout_ == "BNSD") {
    Shape splitable_query{1, 2, 0, 0};
    Shape splitable_key{1, 2, 0, 0};
    Shape splitable_value{1, 2, 0, 0};
    splitable_inputs = {splitable_query, splitable_key, splitable_value};
  } else {
    MS_LOG(ERROR) << "For" << name_ << ": The input layout" << input_layout_ << "is not supported.";
  }
  for (auto index = static_cast<size_t>(ops::kFusedInferAttentionScoreInputPseShiftIndex);
       index < optinal_inputs.size(); index++) {
    if (optinal_inputs[index]) {
      (void)splitable_inputs.emplace_back(optinal_op_strategies[index]);
    }
  }

  std::vector<StrategyPtr> strategy_vector;
  if (GenerateStrategiesForDependentInputs(stage_id, inputs_shape_, splitable_inputs, &strategy_vector) != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << ": Generate strategies for dependent inputs() failed.";
  }
  if (strategy_vector.empty()) {
    MS_LOG(EXCEPTION) << name_ << ": No valid strategy.";
  }
  return strategy_vector;
}

void FusedInferAttentionScoreInfo::ReComputeBatchSplitFlagList() {
  if (optinal_inputs.empty()) {
    SetOptinalInputs();
  }
  split_flag_list_[ops::kFusedInferAttentionScoreInputQueryIndex] = true;
  split_flag_list_[ops::kFusedInferAttentionScoreInputKeyIndex] = true;
  split_flag_list_[ops::kFusedInferAttentionScoreInputValueIndex] = true;
  split_flag_list_[ops::kFusedInferAttentionScoreInputAttnMaskIndex] =
    (optinal_inputs[ops::kFusedInferAttentionScoreInputAttnMaskIndex] && atten_mask_rank > rank_2);
  split_flag_list_[ops::kFusedInferAttentionScoreInputPseShiftIndex] =
    (optinal_inputs[ops::kFusedInferAttentionScoreInputPseShiftIndex] && padding_mask_rank > rank_2);
  split_flag_list_[ops::kFusedInferAttentionScoreInputActualSeqLengthsIndex] =
    optinal_inputs[ops::kFusedInferAttentionScoreInputActualSeqLengthsIndex];
  split_flag_list_[ops::kFusedInferAttentionScoreInputActualSeqLengthsKvIndex] =
    optinal_inputs[ops::kFusedInferAttentionScoreInputActualSeqLengthsKvIndex];
  split_flag_list_[ops::kFusedInferAttentionScoreInputDequantScale1Index] = false;
  split_flag_list_[ops::kFusedInferAttentionScoreInputQuantScale1Index] = false;
  split_flag_list_[ops::kFusedInferAttentionScoreInputDequantScale2Index] = false;
  split_flag_list_[ops::kFusedInferAttentionScoreInputQuantScale2Index] = false;
  split_flag_list_[ops::kFusedInferAttentionScoreInputQuantOffset2Index] = false;
  split_flag_list_[ops::kFusedInferAttentionScoreInputAntiquantScaleIndex] = false;
  split_flag_list_[ops::kFusedInferAttentionScoreInputAntiquantOffsetIndex] = false;
  split_flag_list_[ops::kFusedInferAttentionScoreInputBlockTableIndex] = false;
}

Status FusedInferAttentionScoreInfo::InferMirrorOps() {
  if (OperatorInfo::InferMirrorOps() != SUCCESS) {
    return FAILED;
  }
  if (mirror_ops_.empty()) {
    // No need to insert mirror ops
    return SUCCESS;
  }
  for (size_t i = mirror_ops_.size(); i < ops::kFusedInferAttentionScoreInputsNum; ++i) {
    // Push empty mirror op for optional input
    (void)mirror_ops_.emplace_back(OperatorVector());
  }
  return SUCCESS;
}

void FusedInferAttentionScoreInfo::ReplaceNodeInputOrAttrs() {
  for (auto &cnode : cnodes_) {
    auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    MS_EXCEPTION_IF_NULL(prim);
    auto clone_prim = prim->Clone();
    clone_prim->set_attr(kAttrHeadNum, MakeValue(head_num_ / mp_));
    clone_prim->set_attr(kAttrKVHeadNum, MakeValue(kv_head_num / mp_));
    cnode->set_input(0, NewValueNode(clone_prim)->cast<AnfNodePtr>());
  }
}

REGISTER(FusedInferAttentionScoreInfo);
}  // namespace parallel
}  // namespace mindspore
