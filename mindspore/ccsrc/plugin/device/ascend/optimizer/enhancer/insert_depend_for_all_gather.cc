/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <map>
#include "plugin/device/ascend/optimizer/enhancer/insert_depend_for_all_gather.h"
#include "include/common/utils/utils.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/parallel_context.h"

namespace mindspore {
namespace opt {
/*
namespace {
std::vector<std::pair<AnfNodePtr, int>> GetAllGatherRealOutputNodes(const FuncGraphManagerPtr &manager,
                                                               const AnfNodePtr &node) {
  std::vector<std::pair<AnfNodePtr, int>> res;
  std::queue<std::pair<AnfNodePtr, int>> anf_queue;
  std::vector<AnfNodePtr> visited;
  auto node_users_map = manager->node_users();
  for (const auto &node_pair : node_users_map[node]) {
    anf_queue.push(node_pair);
    visited.push_back(node_pair.first);
  }
  while (!anf_queue.empty()) {
    auto queue_front = anf_queue.front();
    anf_queue.pop();
    if (IsPrimitiveCNode(queue_front.first, prim::kPrimDepend) && queue_front.second == 2) {
      continue;
    }
    if (!IsPrimitiveCNode(queue_front.first, prim::kPrimTupleGetItem) &&
        !IsPrimitiveCNode(queue_front.first, prim::kPrimConcatD) &&
        !IsPrimitiveCNode(queue_front.first, prim::kPrimTransData) &&
        !IsPrimitiveCNode(queue_front.first, prim::kPrimMakeTuple)) {
      res.push_back(queue_front);
      continue;
    }

    for (const auto &node_pair : node_users_map[queue_front.first]) {
      if (std::find(visited.begin(), visited.end(), node_pair.first) != visited.end()) {
        continue;
      }
      if (IsPrimitiveCNode(queue_front.first, prim::kPrimMakeTuple) &&
          IsPrimitiveCNode(node_pair.first, prim::kPrimTupleGetItem)) {
        ValuePtr tuple_index_value = GetValueNode(node_pair.first->cast<CNodePtr>()->input(2));
        MS_EXCEPTION_IF_NULL(tuple_index_value);
        if (!tuple_index_value->isa<Int64Imm>()) {
          MS_LOG(EXCEPTION) << "The index of tuple getitem is not int64";
        }
        auto tupleget_item_index = tuple_index_value->cast<Int64ImmPtr>()->value();
        auto make_tuple_input_index = tupleget_item_index + 1;
        if (make_tuple_input_index != queue_front.second) {
          anf_queue.push(node_pair);
        }
        continue;
      }
      anf_queue.push(node_pair);
      visited.push_back(node_pair.first);
    }
  }
  return res;
}

void InsertDependForZeroPlusPlusAllGather(const FuncGraphPtr &graph,
                                          const std::map<int64_t, AnfNodePtr>& zero_plus_all_gather_node) {
  std::vector<std::vector<std::pair<AnfNodePtr, int>>> real_output_nodes;
  std::vector<std::vector<AnfNodePtr>> real_output_pre_nodes;
  auto manager = graph->manager();
  auto iter = zero_plus_all_gather_node.begin();
  for (int64_t i = 0; i < SizeToInt(zero_plus_all_gather_node.size()); ++i) {
    auto current_node = iter->second;
    auto real_output_node = GetAllGatherRealOutputNodes(manager, current_node);
    real_output_nodes.push_back(real_output_node);
    std::vector<AnfNodePtr> real_output_pre_node;
    for (const auto& node_pair : real_output_node) {
      if (!IsPrimitiveCNode(node_pair.first)) {
        continue;
      }
      real_output_pre_node.push_back(node_pair.first->cast<CNodePtr>()->input(node_pair.second));
    }
    real_output_pre_nodes.push_back(real_output_pre_node);
    ++iter;
  }
  if (real_output_nodes.size() < 2) {
    return;
  }
  // fusion 8 7 6 5
  for (size_t j = real_output_nodes.size() - 2; j > 0; j--) {
    auto real_output_node = real_output_nodes[j+1];
    auto pre_real_output_pre_node = real_output_pre_nodes[j];
    // pre_real_output_pre_node -> depend -> real_output_node
    std::vector<AnfNodePtr> make_tuple_inputs{NewValueNode(prim::kPrimMakeTuple)};
    std::copy(pre_real_output_pre_node.begin(), pre_real_output_pre_node.end(), std::back_inserter(make_tuple_inputs));
    for (const auto& node_pair : real_output_node) {
      if (!node_pair.first->isa<CNode>()) {
        continue;
      }
      std::vector<AnfNodePtr> next_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                             node_pair.first->cast<CNodePtr>()->input(node_pair.second),
                                             graph->NewCNode(make_tuple_inputs)};
      auto cur_new_input = graph->NewCNode(next_inputs);
      cur_new_input->AddAttr("zero_plus_depend", MakeValue(true));
      manager->SetEdge(node_pair.first, node_pair.second, cur_new_input);
    }
  }
}
}
*/
bool InsertDependForAllGather::Run(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  bool changed = false;
  std::vector<AnfNodePtr> node_list = TopoSort(graph->get_return());
  std::map<int64_t, AnfNodePtr> all_gather_node;
  std::map<int64_t, AnfNodePtr> zero_plus_all_gather_node;
  for (auto &node : node_list) {
    MS_EXCEPTION_IF_NULL(node);
    if (!node->cast<CNodePtr>() || !AnfUtils::IsRealKernel(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode->HasAttr(kAttrParallelOptBpAllGather)) {
      zero_plus_all_gather_node[common::AnfAlgo::GetNodeAttr<int64_t>(cnode, kAttrFusion)] = node;
      continue;
    }
    bool is_recompute = cnode->GetAttr(kAttrDuplicated) != nullptr && GetValue<bool>(cnode->GetAttr(kAttrDuplicated));
    if (common::AnfAlgo::GetCNodeName(cnode) == kAllGatherOpName && common::AnfAlgo::HasNodeAttr(kAttrFusion, cnode) &&
        common::AnfAlgo::GetNodeAttr<int64_t>(cnode, kAttrFusion) > 0 && !is_recompute) {
      all_gather_node[common::AnfAlgo::GetNodeAttr<int64_t>(cnode, kAttrFusion)] = node;
    }
  }
  auto iter = all_gather_node.begin();
  for (int64_t i = 0; i < SizeToInt(all_gather_node.size()) - 1; ++i) {
    auto current_node = iter->second;
    auto next_node = (++iter)->second;
    MS_EXCEPTION_IF_NULL(next_node);
    auto next_cnode = next_node->cast<CNodePtr>();
    std::vector<AnfNodePtr> inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                      common::AnfAlgo::GetInputNode(next_cnode, 0), current_node};
    auto new_input = graph->NewCNode(inputs);
    new_input->set_abstract(common::AnfAlgo::GetInputNode(next_cnode, 0)->abstract());
    common::AnfAlgo::SetNodeInput(next_cnode, new_input, 0);
    changed = true;
    if (parallel::ParallelContext::GetInstance()->pipeline_stage_split_num() > 1) {
      continue;
    }
    std::vector<AnfNodePtr> make_tuple_inputs{NewValueNode(prim::kPrimMakeTuple)};
    auto next_cnode_inputs = next_cnode->inputs();
    std::copy(next_cnode_inputs.begin() + 1, next_cnode_inputs.end(), std::back_inserter(make_tuple_inputs));
    std::vector<AnfNodePtr> next_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                           current_node, graph->NewCNode(make_tuple_inputs)};
    auto cur_new_input = graph->NewCNode(next_inputs);
    cur_new_input->AddAttr("opt_shard_depend", MakeValue(true));
    if (current_node->isa<CNode>()) {
      auto manager = graph->manager();
      auto cur_node_users = manager->node_users()[current_node];
      for (const auto &allgather_node_user : cur_node_users) {
        if (!IsPrimitiveCNode(allgather_node_user.first) ||
            IsPrimitiveCNode(allgather_node_user.first, prim::kPrimDepend)) {
          continue;
        }
        auto allgather_node_user_cnode = allgather_node_user.first->cast<CNodePtr>();
        common::AnfAlgo::SetNodeInput(allgather_node_user_cnode, cur_new_input, 0);
      }
    }
  }
  //InsertDependForZeroPlusPlusAllGather(graph, zero_plus_all_gather_node);
  return changed;
}
}  // namespace opt
}  // namespace mindspore
