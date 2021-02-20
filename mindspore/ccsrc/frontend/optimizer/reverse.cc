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

#include "frontend/optimizer/reverse.h"
#include <memory>
#include <queue>
#include <list>
#include <vector>
#include <climits>
#include <utility>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include "utils/utils.h"
#include "ir/func_graph.h"
#include "utils/primitive_utils.h"
#include "pipeline/jit/parse/parse.h"
#include "mindspore/core/base/core_ops.h"

namespace mindspore {
namespace opt {
namespace {
constexpr auto kGradientsFlag = "Gradients";
bool IsBpropNode(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  return node->fullname_with_scope().find(kGradientsFlag) == 0;
}

bool HasReverseCNodeAttr(const AnfNodePtr &node) {
  auto cnode = node->cast<CNodePtr>();
  if (cnode == nullptr) {
    return false;
  }
  auto prim = GetCNodePrimitive(cnode);
  if (prim == nullptr) {
    return false;
  }
  auto prim_reverse_attr = prim->GetAttr(kAttrInvertibleDiff);
  return prim_reverse_attr != nullptr && prim_reverse_attr->isa<BoolImm>() && GetValue<bool>(prim_reverse_attr);
}

std::unordered_map<CNodePtr, std::pair<CNodePtr, FuncGraphPtr>> FindReversedNodesMap(
  const FuncGraphManagerPtr &mng, const std::vector<CNodePtr> &cnodes) {
  MS_EXCEPTION_IF_NULL(mng);
  std::unordered_map<CNodePtr, std::pair<CNodePtr, FuncGraphPtr>> candidate_reversed_nodes;
  for (const auto &cnode : cnodes) {
    MS_EXCEPTION_IF_NULL(cnode);
    if (!HasReverseCNodeAttr(cnode)) {
      continue;
    }
    const auto &node_users = mng->node_users();
    auto output_set_iter = node_users.find(cnode);
    if (output_set_iter == node_users.end()) {
      continue;
    }
    // Now get the first node that has reverse function
    for (const auto &node_index_set : output_set_iter->second) {
      auto output_node = node_index_set.first;
      MS_EXCEPTION_IF_NULL(output_node);
      auto candidate_reversed_node_prim = GetCNodePrimitive(output_node);
      MS_EXCEPTION_IF_NULL(candidate_reversed_node_prim);
      py::function fn = GetReverseFunction(candidate_reversed_node_prim->name());
      if (fn && !py::isinstance<py::none>(fn) && output_node->isa<CNode>()) {
        FuncGraphPtr candidate_reversed_node_func_graph = parse::ParsePythonCode(fn);
        MS_EXCEPTION_IF_NULL(candidate_reversed_node_func_graph);
        candidate_reversed_nodes.insert(
          std::make_pair(cnode, std::make_pair(output_node->cast<CNodePtr>(), candidate_reversed_node_func_graph)));
        break;
      }
    }
  }
  return candidate_reversed_nodes;
}

CNodePtr GetTargetNode(const FuncGraphManagerPtr &mng, const std::vector<CNodePtr> &origin_nodes_topological,
                       const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(mng);
  MS_EXCEPTION_IF_NULL(node);
  const auto &node_users = mng->node_users();
  auto output_set_iter = node_users.find(node);
  if (output_set_iter == node_users.end()) {
    return nullptr;
  }
  int min_index = INT_MAX;
  CNodePtr target_node = nullptr;
  for (const auto &node_index_set : output_set_iter->second) {
    auto output_node = node_index_set.first;
    if (!IsBpropNode(output_node)) {
      continue;
    }
    auto output_cnode = output_node->cast<CNodePtr>();
    auto topo_iter = std::find(origin_nodes_topological.begin(), origin_nodes_topological.end(), output_cnode);
    auto cur_index = std::distance(origin_nodes_topological.begin(), topo_iter);
    if (topo_iter != origin_nodes_topological.end() && min_index > cur_index) {
      min_index = cur_index;
      target_node = output_cnode;
    }
  }
  return target_node;
}

void ReplaceBpropNodes(const FuncGraphPtr &graph, const AnfNodePtr &node, const CNodePtr &reversed_node) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(reversed_node);
  auto mng = graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  const auto &node_users = mng->node_users();
  auto output_set_iter = node_users.find(node);
  if (output_set_iter == node_users.end()) {
    return;
  }
  const auto output_map = output_set_iter->second;
  for (const auto &node_index_set : output_map) {
    auto output_node = node_index_set.first;
    MS_EXCEPTION_IF_NULL(output_node);
    if (!IsBpropNode(output_node)) {
      continue;
    }
    auto output_cnode = output_node->cast<CNodePtr>();
    std::vector<AnfNodePtr> new_bprop_inputs{};
    for (const auto &input : output_cnode->inputs()) {
      MS_EXCEPTION_IF_NULL(input);
      if (input == node) {
        new_bprop_inputs.emplace_back(reversed_node);
      } else {
        new_bprop_inputs.emplace_back(input);
      }
    }
    auto new_bprop_node = graph->NewCNode(new_bprop_inputs);
    new_bprop_node->set_abstract(output_cnode->abstract());
    new_bprop_node->set_scope(output_cnode->scope());
    mng->Replace(output_cnode, new_bprop_node);
  }
}

CNodePtr ConstructReversedNode(const FuncGraphPtr &graph, const AnfNodePtr &node, const AnfNodePtr &output_node,
                               const CNodePtr &target_node, const FuncGraphPtr &output_node_func_graph) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(output_node);
  MS_EXCEPTION_IF_NULL(target_node);
  MS_EXCEPTION_IF_NULL(output_node_func_graph);
  const auto &target_node_inputs = target_node->inputs();
  std::vector<AnfNodePtr> make_tuple_inputs{NewValueNode(prim::kPrimMakeTuple)};
  std::copy_if(std::begin(target_node_inputs), std::end(target_node_inputs), std::back_inserter(make_tuple_inputs),
               [node](const AnfNodePtr &target_node_input) {
                 return target_node_input != node && target_node_input->isa<CNode>();
               });
  std::vector<AnfNodePtr> depend_inputs{NewValueNode(prim::kPrimDepend), output_node,
                                        graph->NewCNode(make_tuple_inputs)};
  auto depend_node = graph->NewCNode(depend_inputs);
  MS_EXCEPTION_IF_NULL(depend_node);
  std::vector<AnfNodePtr> reversed_node_input{NewValueNode(output_node_func_graph), depend_node};
  return graph->NewCNode(reversed_node_input);
}

}  // namespace
void InsertReversedNodes(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto mng = graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> origin_nodes_topological(orders.begin(), orders.end());
  // Get the node pair that contains the node to perform reverse computation and the corresponding reversed node.
  std::unordered_map<CNodePtr, std::pair<CNodePtr, FuncGraphPtr>> reverse_nodes_map =
    FindReversedNodesMap(mng, origin_nodes_topological);
  for (const auto &reverse_node_pair : reverse_nodes_map) {
    auto node = reverse_node_pair.first;
    auto output_node_pair = reverse_node_pair.second;
    auto output_node = output_node_pair.first;
    auto output_node_func_graph = output_node_pair.second;
    // Get the inputs of the first target node in the topological sequence. The reversed nodes should
    // not be executed until these inputs are ready.
    auto target_node = GetTargetNode(mng, origin_nodes_topological, node);
    if (target_node == nullptr) {
      continue;
    }
    // Constructed reversed node.
    auto reversed_node = ConstructReversedNode(graph, node, output_node, target_node, output_node_func_graph);
    // Replace bprop node with reversed node as input.
    ReplaceBpropNodes(graph, node, reversed_node);
  }
}
}  // namespace opt
}  // namespace mindspore
