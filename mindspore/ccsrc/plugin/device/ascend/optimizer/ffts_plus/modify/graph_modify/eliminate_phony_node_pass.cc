/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/ffts_plus/modify/graph_modify/eliminate_phony_node_pass.h"
#include <vector>
#include <memory>
#include <string>
#include <utility>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "frontend/optimizer/opt.h"
#include "backend/common/optimizer/helper.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kPhonySplitInputSize = 1;

bool CheckInOut(const AnfNodePtr &phony_concat, const AnfNodePtr &phony_split) {
  size_t concat_input_num = common::AnfAlgo::GetInputTensorNum(phony_concat);
  size_t split_output_num = common::AnfAlgo::GetOutputTensorNum(phony_split);
  if (concat_input_num != split_output_num) {
    return false;
  }
  for (size_t i = 0; i < concat_input_num; ++i) {
    auto concat_input_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(phony_concat, i);
    auto split_output_shape = common::AnfAlgo::GetOutputInferShape(phony_split, i);
    if (concat_input_shape != split_output_shape) {
      return false;
    }
  }
  return true;
}
}  // namespace

const BaseRef EliminatePhonyNode::DefinePattern() const {
  VarPtr seq_var = std::make_shared<SeqVar>();
  VectorRef phony_concat({prim::kPrimPhonyConcat, seq_var});
  VectorRef phony_split({prim::kPrimPhonySplit, phony_concat});
  return phony_split;
}

const AnfNodePtr EliminatePhonyNode::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                             const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto phony_split = CheckAnfNodeIfCNodeAndInputSize(node, kPhonySplitInputSize);
  auto concat_node = phony_split->input(1);
  auto phony_concat = concat_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(phony_concat);
  if (!CheckInOut(phony_concat, phony_split)) {
    return nullptr;
  }

  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto node_users = manager->node_users()[phony_split];
  for (const auto &node_index : node_users) {
    AnfNodePtr user_node = node_index.first;
    MS_EXCEPTION_IF_NULL(user_node);
    if (common::AnfAlgo::CheckPrimitiveType(user_node, prim::kPrimTupleGetItem)) {
      size_t index = LongToSize(GetGetitemIndex(user_node));
      manager->Replace(user_node, phony_concat->input(index + 1));
    }
  }
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
