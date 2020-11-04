/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "backend/optimizer/ascend/enhancer/build_control_for_broadcast.h"
#include <vector>
#include <set>
#include <memory>
#include "backend/optimizer/common/helper.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "utils/utils.h"
#include "base/core_ops.h"

namespace mindspore {
namespace opt {
namespace {
const std::set<std::string> kUserNodesExcludeList = {prim::kPrimCast->name(), kTransDataOpName, kMemCpyAsyncOpName};

// If input is a memcpy_async, then get memcpy_async's input
AnfNodePtr GetInput(const CNodePtr &cnode, int index) {
  MS_EXCEPTION_IF_NULL(cnode);
  auto input = AnfAlgo::GetInputNode(cnode, index);
  MS_EXCEPTION_IF_NULL(input);
  if (input->isa<CNode>()) {
    auto input_cnode = input->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(input_cnode);
    if (AnfAlgo::GetCNodeName(input_cnode) == kMemCpyAsyncOpName) {
      return AnfAlgo::GetInputNode(input_cnode, 0);
    }
  }
  return input;
}

// Get node's all output nodes exclude source node. If Cast or TransData, get output nodes recursively.
void GetRealOutputNodes(const FuncGraphManagerPtr &manager, const AnfNodePtr &node, const AnfNodePtr &source_node,
                        std::set<AnfNodePtr> *output_nodes) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(source_node);
  MS_EXCEPTION_IF_NULL(output_nodes);
  for (const auto &node_index : manager->node_users()[node]) {
    auto output = node_index.first;
    MS_EXCEPTION_IF_NULL(output);
    if (output == source_node || !AnfAlgo::IsRealKernel(output)) {
      continue;
    }
    auto cnode = output->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    if (kUserNodesExcludeList.find(AnfAlgo::GetCNodeName(cnode)) != kUserNodesExcludeList.end()) {
      GetRealOutputNodes(manager, cnode, source_node, output_nodes);
    } else {
      output_nodes->insert(output);
    }
  }
}

CNodePtr CreateControlDepend(const FuncGraphPtr &graph, const CNodePtr &broadcast,
                             const std::set<AnfNodePtr> &control_nodes) {
  MS_EXCEPTION_IF_NULL(graph);
  std::vector<AnfNodePtr> control_depend_inputs = {NewValueNode(prim::kPrimControlDepend)};
  control_depend_inputs.emplace_back(broadcast);
  if (control_nodes.size() == 1) {
    control_depend_inputs.emplace_back(*control_nodes.begin());
  } else {
    std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
    make_tuple_inputs.insert(make_tuple_inputs.end(), control_nodes.begin(), control_nodes.end());
    AnfNodePtr make_tuple = graph->NewCNode(make_tuple_inputs);
    MS_EXCEPTION_IF_NULL(make_tuple);
    control_depend_inputs.emplace_back(make_tuple);
  }
  return graph->NewCNode(control_depend_inputs);
}
}  // namespace

const BaseRef BuildControlForBroadcast::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  auto prim = std::make_shared<Primitive>(kBroadcastOpName);
  return VectorRef({prim, Xs});
}

// If there is Broadcast(para1, para2) and CNode1(para1), CNode2(para2),
// we need create ControlDepend(Broadcast, (CNode1, CNode2)), and add it to the graph.
// To make sure Broadcast execute before CNode1 and CNode2
const AnfNodePtr BuildControlForBroadcast::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                   const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto broadcast = node->cast<CNodePtr>();
  if (broadcast == nullptr) {
    return nullptr;
  }
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  std::set<AnfNodePtr> control_nodes;
  for (size_t i = 0; i < broadcast->size() - 1; ++i) {
    auto input = GetInput(broadcast, i);
    MS_EXCEPTION_IF_NULL(input);
    if (input->isa<Parameter>()) {
      GetRealOutputNodes(manager, input, node, &control_nodes);
    }
  }

  if (control_nodes.empty()) {
    return nullptr;
  }
  CNodePtr control_depend = CreateControlDepend(graph, broadcast, control_nodes);

  auto graph_output = graph->output();
  if (graph_output == nullptr || !graph_output->isa<CNode>()) {
    return nullptr;
  }
  auto output = graph_output->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(output);
  if (AnfAlgo::GetCNodeName(output) == prim::kPrimMakeTuple->name() ||
      AnfAlgo::GetCNodeName(output) == prim::kPrimDepend->name()) {
    output->add_input(control_depend);
  } else {
    std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple), output, control_depend};
    AnfNodePtr make_tuple = graph->NewCNode(make_tuple_inputs);
    MS_EXCEPTION_IF_NULL(make_tuple);
    (void)manager->Replace(output, make_tuple);
  }
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
