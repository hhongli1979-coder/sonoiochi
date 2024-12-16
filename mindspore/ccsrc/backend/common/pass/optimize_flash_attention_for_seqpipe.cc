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
#include "backend/common/pass/optimize_flash_attention_for_seqpipe.h"

#include <memory>

#include "mindspore/ops/op_def/nn_ops.h"
#include "ir/graph_utils.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/parallel_context.h"
#include "include/common/utils/anfalgo.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "mindspore/ops/infer/ops_func_impl/flash_attention_score.h"
#include "mindspore/ops/infer/ops_func_impl/flash_attention_score_grad.h"
#include "mindspore/ops/op_def/op_enum.h"
#include "mindspore/ccsrc/include/backend/kernel_info.h"
#include "mindspore/ccsrc/kernel/common_utils.h"

namespace mindspore {
namespace opt {
namespace {
const char kAttrHasModify[] = "has_modify";
enum OpAttrUpdateMode : int64_t {
  kLeftUpToLeftUp = 0,
  kLeftUpToRightDown = 1,
  kRightDownToRightDown = 2,
};

const std::map<int64_t, int64_t> opAttrUpdateMap = {{ops::kSparseDefaultMask, kLeftUpToLeftUp},
                                                    {ops::kSparseLeftUpCausal, kLeftUpToRightDown},
                                                    {ops::kSparseRightDownCausal, kRightDownToRightDown},
                                                    {ops::kSparseBand, kRightDownToRightDown},
                                                    {ops::kSparseBlockLocal, kLeftUpToRightDown}};

const std::map<int64_t, std::string> layoutMap = {
  {ops::FASInputLayoutMode::BSH, "BSH"}, {ops::FASInputLayoutMode::BNSD, "BNSD"},
  {ops::FASInputLayoutMode::SBH, "SBH"}, {ops::FASInputLayoutMode::BSND, "BSND"},
  {ops::FASInputLayoutMode::TND, "TND"}, {ops::FASInputLayoutMode::TH, "TH"},
  {ops::FASInputLayoutMode::NSD, "NSD"}, {ops::FASInputLayoutMode::SH, "SH"}};

int64_t LongAdd(int64_t base, int64_t shift) {
  int64_t result;
  if (shift > 0) {
    if (base > INT_MAX - shift) {
      result = INT_MAX;
    } else {
      result = base + shift;
    }
  } else {
    if (base < INT_MIN - shift) {
      result = INT_MIN;
    } else {
      result = base + shift;
    }
  }
  return result;
}

int64_t InferSeqDimByInputLayout(int64_t input_layout) {
  if (layoutMap.find(input_layout) == layoutMap.end()) {
    MS_LOG(EXCEPTION) << "Invalid input layout: " << input_layout;
  }
  auto input_layout_str = layoutMap.at(input_layout);
  auto dim = input_layout_str.find('S');
  if (dim != std::string::npos) {
    return dim;
  }
  dim = input_layout_str.find('T');
  if (dim != std::string::npos) {
    return dim;
  }
  MS_LOG(EXCEPTION) << "Cannot find seq dim in layout: " << input_layout_str;
}

template <typename T>
T GetInputValueFromCNode(const CNodePtr &cnode, size_t index) {
  MS_EXCEPTION_IF_NULL(cnode);
  auto inputs = cnode->inputs();
  if (index >= inputs.size()) {
    MS_LOG_WITH_NODE(EXCEPTION, cnode) << "The input index (" << index << ") is exceed of inputs size ("
                                       << inputs.size() << ").";
  }
  auto input_node = inputs[index];
  MS_EXCEPTION_IF_NULL(input_node);
  if (!input_node->isa<ValueNode>()) {
    MS_LOG_WITH_NODE(EXCEPTION, cnode) << "The input index (" << index << ") is not a value node.";
  }
  auto value = input_node->cast<ValueNodePtr>()->value();
  MS_EXCEPTION_IF_NULL(value);
  return GetValue<T>(value);
}

std::tuple<int64_t, int64_t> GetAttentionMaskAttrs(const int64_t sparse_mode, const int64_t pre_tokens,
                                                   const int64_t next_tokens, const int64_t seq_chunk_id,
                                                   const int64_t seq_chunk_num, int64_t q_seq_len, int64_t kv_seq_len) {
  int64_t q_len_each_split = q_seq_len / seq_chunk_num;
  int64_t new_pre_tokens =
    (sparse_mode == ops::kSparseDefaultMask || sparse_mode == ops::kSparseBand) ? pre_tokens : q_seq_len;
  int64_t new_next_tokens =
    (sparse_mode == ops::kSparseDefaultMask || sparse_mode == ops::kSparseBand) ? next_tokens : 0;
  switch (opAttrUpdateMap.at(sparse_mode)) {
    case kLeftUpToLeftUp:
      new_pre_tokens = LongAdd(new_pre_tokens, -seq_chunk_id * q_len_each_split);
      new_next_tokens = LongAdd(new_next_tokens, seq_chunk_id * q_len_each_split);
      break;
    case kLeftUpToRightDown:
      new_pre_tokens = LongAdd(new_pre_tokens, (kv_seq_len - (seq_chunk_id + 1) * q_len_each_split));
      new_next_tokens = LongAdd(new_next_tokens, -(kv_seq_len - (seq_chunk_id + 1) * q_len_each_split));
      break;
    case kRightDownToRightDown:
      new_pre_tokens = LongAdd(new_pre_tokens, (seq_chunk_num - seq_chunk_id - 1) * (q_seq_len / seq_chunk_num));
      new_next_tokens = LongAdd(new_next_tokens, -(seq_chunk_num - seq_chunk_id - 1) * (q_seq_len / seq_chunk_num));
      break;
    default:
      MS_LOG(EXCEPTION) << "Invalid sparse mode " << sparse_mode << ", sparse mode should be one of [0, 2, 3, 4].";
  }
  return std::make_tuple(new_pre_tokens, new_next_tokens);
}

void SetKernelInfoForScalarNode(const FuncGraphPtr &func_graph, const ValueNodePtr &value_node) {
  MS_EXCEPTION_IF_NULL(value_node);
  auto kernel_info = std::make_shared<device::KernelInfo>();
  MS_EXCEPTION_IF_NULL(kernel_info);
  value_node->set_kernel_info(kernel_info);
  auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();

  auto type_id = value_node->value()->type()->type_id();
  std::vector<std::string> inputs_format = {kOpFormat_DEFAULT};
  std::vector<TypeId> inputs_type = {type_id};
  std::vector<std::string> outputs_format = {kOpFormat_DEFAULT};
  std::vector<TypeId> outputs_type = {type_id};

  auto abs_type = AnfAlgo::GetAbstractObjectType(value_node->abstract());
  std::vector<kernel::KernelObjectType> input_obj_type = {kernel::TypeIdToKernelObjectType(abs_type)};
  std::vector<kernel::KernelObjectType> output_obj_type = {kernel::TypeIdToKernelObjectType(abs_type)};

  builder->SetInputsFormat(inputs_format);
  builder->SetInputsDeviceType(inputs_type);
  builder->SetOutputsFormat(outputs_format);
  builder->SetOutputsDeviceType(outputs_type);
  builder->SetInputsKernelObjectType(input_obj_type);
  builder->SetOutputsKernelObjectType(output_obj_type);
  AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), value_node.get());
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  kernel_graph->AddValueNodeToGraph(value_node);
}
}  // namespace
bool OptimizeFlashAttentionForSeqpipe::Run(const FuncGraphPtr &func_graph) {
  // Only pipeline parallel need run this pass
  auto parallel_context = parallel::ParallelContext::GetInstance();
  MS_EXCEPTION_IF_NULL(parallel_context);
  auto stages = parallel_context->pipeline_stage_split_num();
  auto grad_accu_num = parallel_context->grad_accumulation_step();
  if (common::GetEnv("ENABLE_FA_OPT") != "1" || (stages <= 1 && grad_accu_num <= 1)) {
    MS_LOG(ERROR) << "Skip OptimizeFlashAttentionForSeqpipe";
    return false;
  }

  MS_EXCEPTION_IF_NULL(func_graph);
  std::vector<CNodePtr> genmasks;
  std::set<int64_t> fusion_set;
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  std::vector<AnfNodePtr> node_list = TopoSort(func_graph->get_return());

  // Get all GenMasks with fusion attr
  bool change = false;
  for (auto &node : node_list) {
    if (!IsOneOfPrimitiveCNode(node, {prim::kPrimFlashAttentionScore, prim::kPrimFlashAttentionScoreGrad})) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    if (!cnode->HasAttr("seq_chunk") || cnode->HasAttr(kAttrHasModify)) {
      continue;
    }
    auto seq_chunk_id = GetValue<int64_t>(cnode->GetAttr("seq_chunk"));
    auto seq_chunk_num_str = common::GetEnv("SEQ_CHUNK_NUM");
    if (seq_chunk_num_str == "") {
      MS_LOG(EXCEPTION) << "Please export SEQ_CHUN_NUM=%d by seqpipe split num.";
    }
    int64_t seq_chunk_num = std::stoi(seq_chunk_num_str);

    size_t pre_tokens_index;
    size_t next_tokens_index;
    size_t sparse_mode_index;
    size_t input_layout_index;
    size_t query_index;
    size_t key_index;
    if (IsPrimitiveCNode(cnode, prim::kPrimFlashAttentionScore)) {
      pre_tokens_index = ops::kFlashAttentionScoreInputPreTokensIndex + 1;
      next_tokens_index = ops::kFlashAttentionScoreInputNextTokensIndex + 1;
      sparse_mode_index = ops::kFlashAttentionScoreInputSparseModeIndex + 1;
      input_layout_index = ops::kFlashAttentionScoreInputLayoutIndex + 1;
      query_index = ops::kFlashAttentionScoreInputQueryIndex + 1;
      key_index = ops::kFlashAttentionScoreInputKeyIndex + 1;
    } else {
      pre_tokens_index = ops::kFASGradInputPreTokensIndex + 1;
      next_tokens_index = ops::kFASGradInputNextTokensIndex + 1;
      sparse_mode_index = ops::kFASGradInputSparseModeIndex + 1;
      input_layout_index = ops::kFASGradInputLayoutIndex + 1;
      query_index = ops::kFASGradInputQueryIndex + 1;
      key_index = ops::kFASGradInputKeyIndex + 1;
    }

    auto pre_tokens = GetInputValueFromCNode<int64_t>(cnode, pre_tokens_index);
    auto next_tokens = GetInputValueFromCNode<int64_t>(cnode, next_tokens_index);
    auto sparse_mode = GetInputValueFromCNode<int64_t>(cnode, sparse_mode_index);
    auto input_layout = GetInputValueFromCNode<int64_t>(cnode, input_layout_index);
    auto seq_dim = InferSeqDimByInputLayout(input_layout);
    auto query_shape = common::AnfAlgo::GetOutputInferShape(cnode->input(query_index), 0);
    auto key_shape = common::AnfAlgo::GetOutputInferShape(cnode->input(key_index), 0);
    auto q_seq_len = query_shape[seq_dim] * seq_chunk_num;
    auto kv_seq_len = key_shape[seq_dim];

    // Get new attr
    int64_t new_pre_tokens;
    int64_t new_next_tokens;
    std::tie(new_pre_tokens, new_next_tokens) =
      GetAttentionMaskAttrs(sparse_mode, pre_tokens, next_tokens, seq_chunk_id, seq_chunk_num, q_seq_len, kv_seq_len);
    auto new_sparse_mode = sparse_mode != ops::kSparseDefaultMask ? ops::kSparseBand : sparse_mode;

    // Set new input
    auto new_pre_tokens_node = NewValueNode(MakeValue(new_pre_tokens));
    new_pre_tokens_node->set_abstract(cnode->input(pre_tokens_index)->abstract());
    SetKernelInfoForScalarNode(func_graph, new_pre_tokens_node);

    auto new_next_tokens_node = NewValueNode(MakeValue(new_next_tokens));
    new_next_tokens_node->set_abstract(cnode->input(next_tokens_index)->abstract());
    SetKernelInfoForScalarNode(func_graph, new_next_tokens_node);

    manager->SetEdge(cnode, pre_tokens_index, new_pre_tokens_node);
    manager->SetEdge(cnode, next_tokens_index, new_next_tokens_node);
    if (new_sparse_mode != sparse_mode) {
      auto new_sparse_mode_node = NewValueNode(MakeValue(new_sparse_mode));
      new_sparse_mode_node->set_abstract(cnode->input(sparse_mode_index)->abstract());
      SetKernelInfoForScalarNode(func_graph, new_sparse_mode_node);
      manager->SetEdge(cnode, sparse_mode_index, new_sparse_mode_node);
    }
    cnode->AddAttr(kAttrHasModify, MakeValue<bool>(true));
    change = true;
    MS_LOG(INFO) << "For seq_chunk " << seq_chunk_id << ", change pre_token from " << pre_tokens << " to "
                 << new_pre_tokens << ", change next_token from " << next_tokens << " to " << new_next_tokens
                 << ", sparse_mode from " << sparse_mode << " to " << new_sparse_mode << ", q_seq_len: " << q_seq_len
                 << ", kv_seq_len: " << kv_seq_len << ", node: " << cnode->fullname_with_scope();
  }
  return change;
}
}  // namespace opt
}  // namespace mindspore
