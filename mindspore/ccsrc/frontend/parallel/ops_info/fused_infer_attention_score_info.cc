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
#include "ops/op_enum.h"

namespace mindspore {
using mindspore::ops::FASInputLayoutMode;
using mindspore::ops::FusedInferAttentionScoreInputIndex;
namespace parallel {
namespace {
constexpr size_t kInputQueryBatchDimBSH = 0;
constexpr size_t kInputQuerySeqDimBSH = 1;
constexpr size_t kInputQueryHiddenDimBSH = 2;
constexpr size_t kInputQueryBatchDimBNSD = 0;
constexpr size_t kInputQueryNDimBNSD = 1;
constexpr size_t kInputQuerySeqDimBNSD = 2;
constexpr size_t kInputQueryHiddenDimBNSD = 3;
constexpr size_t kInputQueryBatchDimBSND = 0;
constexpr size_t kInputQuerySeqDimBSND = 1;
constexpr size_t kInputQueryNDimBSND = 2;
constexpr size_t kInputQueryHiddenDimBSND = 3;
constexpr size_t rank_2 = 2;
constexpr size_t rank_3 = 3;
}  // namespace

template <typename T>
void SetValueInputToCNode(const CNodePtr &cnode, size_t index, T value) {
  MS_EXCEPTION_IF_NULL(cnode);
  auto inputs = cnode->inputs();
  if (index >= inputs.size()) {
    MS_LOG(EXCEPTION) << "The input index (" << index << ") is exceed of inputs size (" << inputs.size() << ").";
  }
  auto func_graph = cnode->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  auto value_node = NewValueNode(MakeValue(value));
  MS_EXCEPTION_IF_NULL(value_node);
  manager->SetEdge(cnode, index, value_node);
}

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
  optinal_inputs.resize(ops::kFusedInferAttentionScoreInputKvPaddingSizeIndex + 1, true);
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
  // 为了后续对optional input的strategy进行检查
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
  MS_EXCEPTION_IF_NULL(cnode_);
  auto inputs = cnode_->inputs();

  auto head_num_node = inputs[ops::kFusedInferAttentionScoreInputNumHeadsIndex + 1];
  MS_EXCEPTION_IF_NULL(head_num_node);
  if (!head_num_node->isa<ValueNode>()) {
    MS_LOG(EXCEPTION) << "The head_num input is not a value node.";
  }
  auto head_num_value = head_num_node->cast<ValueNodePtr>()->value();
  MS_EXCEPTION_IF_NULL(head_num_value);
  head_num_ = GetValue<int64_t>(head_num_value);

  auto kv_head_node = inputs[ops::kFusedInferAttentionScoreInputNumKeyValueHeadsIndex + 1];
  MS_EXCEPTION_IF_NULL(kv_head_node);
  if (!kv_head_node->isa<ValueNode>()) {
    MS_LOG(EXCEPTION) << "The NumKeyValueHeads input is not a value node.";
  }
  auto kv_head_value = kv_head_node->cast<ValueNodePtr>()->value();
  MS_EXCEPTION_IF_NULL(kv_head_value);
  kv_head_num = GetValue<int64_t>(kv_head_value);

  auto input_layout_node = inputs[ops::kFusedInferAttentionScoreInputLayoutIndex + 1];
  MS_EXCEPTION_IF_NULL(input_layout_node);
  if (!input_layout_node->isa<ValueNode>()) {
    MS_LOG(EXCEPTION) << "The NumKeyValueHeads input is not a value node.";
  }
  auto input_layout_value = input_layout_node->cast<ValueNodePtr>()->value();
  MS_EXCEPTION_IF_NULL(input_layout_value);
  input_layout_ = GetValue<int64_t>(input_layout_value);
  SetOptinalInputs();
  return SUCCESS;
}

Status FusedInferAttentionScoreInfo::CheckStrategy(const StrategyPtr &strategy) {
  std::vector<std::vector<int64_t>> squashed_stra;
  std::vector<std::vector<int64_t>> squashed_shape;
  if (strategy == nullptr) {
    MS_LOG(ERROR) << name_ << ": The strategy is null.";
    return FAILED;
  }

  if (!strategy->HasTupleInTupleStrategy()) {
    MS_LOG(ERROR) << name_ << "for key and value, The strategy must be tuple in tuple.";
    return FAILED;
  }
  // 获取strategies
  NewStrategies stra = strategy->GetInputNewDim();
  if (stra.empty()) {
    MS_LOG(ERROR) << name_ << ": Strategy size must be larger than 1.";
    return FAILED;
  }
  auto query_strategys = stra[ops::kFusedInferAttentionScoreInputQueryIndex]->GetAllElements();
  auto query_strategy = query_strategys[0];
  auto key_strategys = stra[ops::kFusedInferAttentionScoreInputKeyIndex]->GetAllElements();
  auto value_strategys = stra[ops::kFusedInferAttentionScoreInputValueIndex]->GetAllElements();
  // 判断'query' 'key' and 'value'切分策略相同
  if (key_strategys.size() != value_strategys.size()) {
    MS_LOG(ERROR) << "For " << name_ << " : The num of in_strategy among 'key' and 'value' must be same.";
    return FAILED;
  }
  bool keyEqual =
    std::all_of(key_strategys.begin(), key_strategys.end(), [query_strategy](auto x) { return x == query_strategy; });
  if (!keyEqual || !std::equal(key_strategys.begin(), key_strategys.end(), value_strategys.begin())) {
    MS_LOG(ERROR) << "For " << name_ << " : The in_strategy among 'query' 'key' and 'value' must be same.";
    return FAILED;
  }
  // stra 和 shape list展平 shapevalue and shapelist into one vector
  // 例如: ((1,2), ((1,2), (1,2))) -> ((1,2), (1,2), (1,2))

  for (size_t i = 0; i < stra.size(); ++i) {
    if (stra[i]->is_list() != inputs_shape_new_[i]->is_list()) {
      MS_LOG(ERROR) << name_ << ": The strategy and shape must be both list or both value.";
      return FAILED;
    }
    auto shape_element = inputs_shape_new_[i]->GetAllElements();
    auto stra_element = stra[i]->GetAllElements();
    squashed_stra.insert(squashed_stra.end(), stra_element.begin(), stra_element.end());
    squashed_shape.insert(squashed_shape.end(), shape_element.begin(), shape_element.end());
  }
  // 判断stra和shape维度相同，且可以被整除
  if (CheckStrategyByVector(squashed_stra, squashed_shape) != SUCCESS) {
    return FAILED;
  }
  // 针对input_layout_ 获取query_strategy (B,H) /(B,N)轴的切分策略-->(dp_, mp_)
  switch (input_layout_) {
    case FASInputLayoutMode::BSH:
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
      break;
    case FASInputLayoutMode::BNSD:
      if (!CheckStrategy(query_strategy[kInputQuerySeqDimBNSD], 1, "S-Dimention", "query") ||
          !CheckStrategy(query_strategy[kInputQueryHiddenDimBNSD], 1, "D-Dimention", "query")) {
        return FAILED;
      }
      dp_ = query_strategy[kInputQueryBatchDimBNSD];
      mp_ = query_strategy[kInputQueryNDimBNSD];
      break;
    case FASInputLayoutMode::BSND:
      if (!CheckStrategy(query_strategy[kInputQuerySeqDimBSND], 1, "S-Dimention", "query") ||
          !CheckStrategy(query_strategy[kInputQueryHiddenDimBSND], 1, "D-Dimention", "query")) {
        return FAILED;
      }
      dp_ = query_strategy[kInputQueryBatchDimBSND];
      mp_ = query_strategy[kInputQueryNDimBSND];
      break;
    default:
      MS_LOG(ERROR) << "For" << name_ << ": The input layout" << input_layout_ << "is not supported.";
      return FAILED;
  }
  //
  if (optinal_inputs.empty()) {
    SetOptinalInputs();
  }
  // 检查optional input的strategy为{}
  GenerateExpectStrategies();
  size_t s_index = ops::kFusedInferAttentionScoreInputPseShiftIndex;
  for (size_t index = s_index; index < optinal_inputs.size(); index++) {
    if (optinal_inputs[index]) {
      Shape expect_strategy = expect_strategies[index];
      auto actual_strategys = stra[s_index++]->GetAllElements();
      if (actual_strategys.size() > 1) {
        MS_LOG(ERROR) << "For" << name_ << ": The in_strategy for " << index << " cannot be list.";
      }
      if (expect_strategy != actual_strategys[0]) {
        MS_LOG(ERROR) << "For" << name_ << ": The in_strategy for " << index << " must be " << expect_strategy
                      << ", but got " << actual_strategys[0];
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
  Shape validMap;
  switch (input_layout_) {
    case FASInputLayoutMode::BSH:
      // (b, h) -> (dp_, mp_) -> (1, 0)
      validMap = Shape{1, -1, 0};  // query
      break;
    case FASInputLayoutMode::BNSD:
      // (b, n) -> (dp_, mp_) -> (1, 0)  BSND -> (1 ,0, , )
      validMap = Shape{1, 0, -1, -1};
      break;
    case FASInputLayoutMode::BSND:
      // (b, n) -> (dp_, mp_) -> (1, 0)  BSND -> (1 , ,0, )
      validMap = Shape{1, -1, 0, -1};
      break;
    default:
      MS_LOG(ERROR) << "For" << name_ << ": The input layout" << input_layout_ << "is not supported.";
      return FAILED;
  }
  // query
  std::vector<ShapeBasePtr> query_tensorist_map_idx = {std::make_shared<ShapeValue>(validMap)};
  std::vector<ShapeBasePtr> key_value_tensorist_map_idx;
  for (size_t i = 0; i < inputs_shape_new_[ops::kFusedInferAttentionScoreInputKeyIndex]->size(); i++) {
    key_value_tensorist_map_idx.emplace_back(std::make_shared<ShapeValue>(validMap));
  }
  inputs_tensor_map_new_.emplace_back(std::make_shared<ShapeList>(query_tensorist_map_idx));      // query
  inputs_tensor_map_new_.emplace_back(std::make_shared<ShapeList>(key_value_tensorist_map_idx));  // key
  inputs_tensor_map_new_.emplace_back(std::make_shared<ShapeList>(key_value_tensorist_map_idx));  // value
  outputs_tensor_map_new_.emplace_back(std::make_shared<ShapeValue>(validMap));                   // attention_out
  outputs_tensor_map_new_.emplace_back(std::make_shared<ShapeValue>(validMap));                   // softmax_lse

  for (auto index = static_cast<size_t>(ops::kFusedInferAttentionScoreInputPseShiftIndex);
       index < optinal_inputs.size(); index++) {
    if (optinal_inputs[index]) {
      std::vector<ShapeBasePtr> optinal_inputs_map_idx = {std::make_shared<ShapeValue>(optinal_tensor_map[index])};
      (void)inputs_tensor_map_new_.emplace_back(std::make_shared<ShapeList>(optinal_inputs_map_idx));
    }
  }
  return SUCCESS;
}

std::vector<StrategyPtr> FusedInferAttentionScoreInfo::GenerateOpStrategies(int64_t stage_id) {
  if (optinal_inputs.empty()) {
    SetOptinalInputs();
  }
  Shapes splitable_inputs;
  Shape splitable_query;
  Shape splitable_key;
  Shape splitable_value;
  switch (input_layout_) {
    case FASInputLayoutMode::BSH:
      splitable_query = Shape{1, 0, 2};
      splitable_key = Shape{1, 0, 2};
      splitable_value = Shape{1, 0, 2};
      splitable_inputs = {splitable_query, splitable_key, splitable_value};
      break;
    case FASInputLayoutMode::BNSD:
      splitable_query = Shape{1, 2, 0, 0};
      splitable_key = Shape{1, 2, 0, 0};
      splitable_value = Shape{1, 2, 0, 0};
      splitable_inputs = {splitable_query, splitable_key, splitable_value};
      break;
    case FASInputLayoutMode::BSND:
      splitable_query = Shape{1, 2, 0, 0};
      splitable_key = Shape{1, 2, 0, 0};
      splitable_value = Shape{1, 2, 0, 0};
      splitable_inputs = {splitable_query, splitable_key, splitable_value};
      break;
    default:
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
  for (size_t i = mirror_ops_.size(); i < ops::kFusedInferAttentionScoreInputKvPaddingSizeIndex + 1; ++i) {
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
    SetValueInputToCNode<int64_t>(cnode, ops::kFusedInferAttentionScoreInputNumHeadsIndex + 1, head_num_ / mp_);
    SetValueInputToCNode<int64_t>(cnode, ops::kFusedInferAttentionScoreInputNumKeyValueHeadsIndex + 1,
                                  kv_head_num / mp_);
    cnode->set_input(0, NewValueNode(clone_prim)->cast<AnfNodePtr>());
  }
}

REGISTER(FusedInferAttentionScoreInfo);
}  // namespace parallel
}  // namespace mindspore