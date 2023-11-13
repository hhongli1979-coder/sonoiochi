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

#include "ir/value.h"
#include "frontend/parallel/auto_parallel/graph_costmodel.h"
#include "frontend/parallel/device_manager.h"
#include "frontend/parallel/device_matrix.h"
#include "frontend/parallel/dynamic_creator.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "mindspore/core/ops/incre_flash_attention.h"
#include "mindspore/core/ops/array_ops.h"
#include "frontend/parallel/ops_info/incre_flash_attention_info.h"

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
}  // namespace

bool IncreFlashAttentionInfo::CheckStrategy(int64_t strategy, int64_t true_value, const std::string &dim_name,
                                            const std::string &input_name) {
  if (strategy != true_value) {
    MS_LOG(ERROR) << "For " << name_ << ": The " << dim_name << " of input " << input_name << " should be "
                  << true_value << ", but got strategy: " << strategy;
    return false;
  }
  return true;
}

Status IncreFlashAttentionInfo::GetAttrs() {
  head_num_ = GetIntAttr(kAttrHeadNum);
  kv_head_num_ = GetIntAttr(kAttrKVHeadNum);
  input_layout_ = GetStringAttr(kAttrInputLayout);
  return SUCCESS;
}

bool IncreFlashAttentionInfo::IsParamsNotNone(size_t ifa_index) {
  // 判断input参数是否为不为None；逻辑：如果不为None，则nullptr，如果为None，则不为nullptr
  if (ifa_index >= input_value_.size()) {
    MS_LOG(ERROR) << "ifa_index is bigger than the sise of input_value_!!!";
    return false;
  }
  auto optinal_input_ptr = input_value_[ifa_index];
  if (optinal_input_ptr != nullptr && optinal_input_ptr->isa<None>()) {
    return false;
  }
  return true;
}

bool CheckQKVStrategy(const StrategyPtr &strategy) {
  auto strategies = strategy->GetInputDim();
  auto query_strategy = strategies[ops::kIncreFlashAttentionInputQueryIndex];
  auto key_strategy = strategies[ops::kIncreFlashAttentionInputKeyIndex];
  auto value_strategy = strategies[ops::kIncreFlashAttentionInputValueIndex];
  if (query_strategy != key_strategy || query_strategy != value_strategy) {
    MS_LOG(ERROR) << "For IncreFlashAttention, The in_strategy among 'query' 'key' and 'value' must be same.";
    return false;
  }
  return true;
}

Status IncreFlashAttentionInfo::CheckStrategy(const StrategyPtr &strategy) {
  if (CheckStrategyValue(strategy, inputs_shape_) != SUCCESS || !CheckQKVStrategy(strategy)) {
    return FAILED;
  }

  auto strategies = strategy->GetInputDim();
  auto query_strategy = strategies[ops::kIncreFlashAttentionInputQueryIndex];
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
  // 从padding参数开始check，从strategies中取值，然后跟对应的比较
  std::vector<Shape> full_strategies = {{}, {}, {}, {dp_, 1, 1, 1}, {dp_, 1, 1, 1}, {1}, {}, {}, {}, {}, {}};
  size_t optional_begin = static_cast<size_t>(ops::kIncreFlashAttentionInputPaddingMaskIndex);
  for (size_t i = static_cast<size_t>(ops::kIncreFlashAttentionInputPaddingMaskIndex);
       i < static_cast<size_t>(ops::kIncreFlashAttentionInputsNum); i++) {
    if (IsParamsNotNone(i) && optional_begin < strategies.size()) {
      if (strategies[optional_begin] != full_strategies[i]) {
        MS_LOG(ERROR) << "For" << name_ << ": The in_strategy for " << i << " must be " << full_strategies[i]
                      << ", but got " << strategies[optional_begin];
        return FAILED;
      }
      optional_begin++;
    }
  }
  return SUCCESS;
}

Status IncreFlashAttentionInfo::InferDevMatrixShape() {
  dev_matrix_shape_ = {dp_, mp_};
  return SUCCESS;
}

Status IncreFlashAttentionInfo::InferTensorMap() {
  if (input_layout_ == "BSH") {
    (void)inputs_tensor_map_.emplace_back(Shape{1, -1, 0});
    (void)inputs_tensor_map_.emplace_back(Shape{1, -1, 0});
    (void)inputs_tensor_map_.emplace_back(Shape{1, -1, 0});
    outputs_tensor_map_.push_back({1, -1, 0});
  } else if (input_layout_ == "BNSD") {
    (void)inputs_tensor_map_.emplace_back(Shape{1, 0, -1, -1});
    (void)inputs_tensor_map_.emplace_back(Shape{1, 0, -1, -1});
    (void)inputs_tensor_map_.emplace_back(Shape{1, 0, -1, -1});
    outputs_tensor_map_.push_back({1, 0, -1, -1});
  } else {
    MS_LOG(ERROR) << "For" << name_ << ": The input layout" << input_layout_ << "is not supported.";
    return FAILED;
  }
  for (size_t i = static_cast<size_t>(ops::kIncreFlashAttentionInputPaddingMaskIndex);
       i < static_cast<size_t>(ops::kIncreFlashAttentionInputsNum); i++) {
    if (IsParamsNotNone(i)) {
      (void)inputs_tensor_map_.emplace_back(full_tensor_map_[i]);
    }
  }
  return SUCCESS;
}

std::vector<StrategyPtr> IncreFlashAttentionInfo::GenerateOpStrategies(int64_t stage_id) {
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
  for (size_t i = static_cast<size_t>(ops::kIncreFlashAttentionInputPaddingMaskIndex);
       i < static_cast<size_t>(ops::kIncreFlashAttentionInputsNum); i++) {
    if (IsParamsNotNone(i)) {
      (void)splitable_inputs.emplace_back(full_op_strategies_[i]);
    }
  }

  std::vector<StrategyPtr> sp_vector;
  if (GenerateStrategiesForDependentInputs(stage_id, inputs_shape_, splitable_inputs, &sp_vector) != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << ": Generate strategies for dependent inputs() failed.";
  }
  if (sp_vector.empty()) {
    MS_LOG(EXCEPTION) << name_ << ": No valid strategy.";
  }
  return sp_vector;
}

void IncreFlashAttentionInfo::ReComputeBatchSplitFlagList() {
  split_flag_list_[ops::kIncreFlashAttentionInputQueryIndex] = true;
  split_flag_list_[ops::kIncreFlashAttentionInputKeyIndex] = true;
  split_flag_list_[ops::kIncreFlashAttentionInputValueIndex] = true;
  if (IsParamsNotNone(static_cast<size_t>(ops::kIncreFlashAttentionInputPaddingMaskIndex))) {
    split_flag_list_[ops::kIncreFlashAttentionInputPaddingMaskIndex] = true;
  } else {
    split_flag_list_[ops::kIncreFlashAttentionInputPaddingMaskIndex] = false;
  }
  if (IsParamsNotNone(static_cast<size_t>(ops::kIncreFlashAttentionInputAttnMaskIndex))) {
    split_flag_list_[ops::kIncreFlashAttentionInputAttnMaskIndex] = true;
  } else {
    split_flag_list_[ops::kIncreFlashAttentionInputAttnMaskIndex] = false;
  }
  split_flag_list_[ops::kIncreFlashAttentionInputActualSeqLengths] = false;
  split_flag_list_[ops::kIncreFlashAttentionInputDequantScale1] = false;
  split_flag_list_[ops::kIncreFlashAttentionInputQuantScale1] = false;
  split_flag_list_[ops::kIncreFlashAttentionInputDequantScale2] = false;
  split_flag_list_[ops::kIncreFlashAttentionInputQuantScale2] = false;
  split_flag_list_[ops::kIncreFlashAttentionInputQuantOffset2] = false;
}

Status IncreFlashAttentionInfo::InferMirrorOps() {
  if (OperatorInfo::InferMirrorOps() != SUCCESS) {
    return FAILED;
  }
  if (mirror_ops_.empty()) {
    // No need to insert mirror ops
    return SUCCESS;
  }
  for (size_t i = mirror_ops_.size(); i < ops::kIncreFlashAttentionInputsNum; ++i) {
    // Push empty mirror op for optional input
    (void)mirror_ops_.emplace_back(OperatorVector());
  }
  return SUCCESS;
}

void IncreFlashAttentionInfo::ReplaceNodeInputOrAttrs() {
  for (auto &cnode : cnodes_) {
    auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    prim->set_attr(kAttrHeadNum, MakeValue(head_num_ / mp_));
    if (kv_head_num_ != 0 && (kv_head_num_ % mp_ == 0)) {
      prim->set_attr(kAttrKVHeadNum, MakeValue(kv_head_num_ / mp_));
    }
  }
}

REGISTER(IncreFlashAttentionInfo);
}  // namespace parallel
}  // namespace mindspore
