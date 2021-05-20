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

#include "runtime/framework/control_node_parser.h"
#include "runtime/framework/graph_scheduler.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "utils/config_manager.h"
#include "utils/log_adapter.h"
#include "utils/convert_utils.h"
#include "common/trans.h"

namespace mindspore {
namespace runtime {
using KernelGraph = mindspore::session::KernelGraph;

bool IsCallNode(const AnfNodePtr &node) {
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  auto inputs = cnode->inputs();
  return inputs[0]->isa<CNode>() || (inputs[0]->isa<ValueNode>() && IsValueNode<FuncGraph>(inputs[0]));
}

FuncGraphPtr GetFuncGraphByPartialNode(const AnfNodePtr &node) {
  auto partial_inputs = node->cast<CNodePtr>()->inputs();
  return GetValueNode<FuncGraphPtr>(partial_inputs[1]);
}

std::vector<FuncGraphPtr> GetFuncGraphbyCallNode(const CNodePtr &node) {
  std::vector<FuncGraphPtr> func_graphs;
  auto call_inputs = node->inputs();

  // Call node that the first input is a cnode.
  if (call_inputs[0]->isa<CNode>()) {
    auto cnode = call_inputs[0]->cast<CNodePtr>();
    auto cnode_inputs = cnode->inputs();

    // The input cnode is a switch node.
    if (AnfAlgo::CheckPrimitiveType(cnode, prim::kPrimSwitch)) {
      for (size_t i = kSwitchTrueBranchPos; i < cnode_inputs.size(); ++i) {
        // Get funcgraph in partial node.
        if (IsPrimitiveCNode(cnode_inputs[i], prim::kPrimPartial)) {
          func_graphs.emplace_back(GetFuncGraphByPartialNode(cnode_inputs[i]));
        }
      }
    } else if (AnfAlgo::CheckPrimitiveType(cnode, prim::kPrimSwitchLayer) &&
               AnfAlgo::CheckPrimitiveType(cnode_inputs[kSwitchLayerBranchPos], prim::kPrimMakeTuple)) {
      // The input cnode is a switchlayer node.
      auto tuple_inputs = cnode_inputs[kSwitchLayerBranchPos]->cast<CNodePtr>()->inputs();

      // Get funcgraphs in maketuple node.
      for (size_t i = 1; i < tuple_inputs.size(); ++i) {
        if (AnfAlgo::CheckPrimitiveType(tuple_inputs[i], prim::kPrimPartial)) {
          func_graphs.emplace_back(GetFuncGraphByPartialNode(cnode_inputs[i]));
        } else if (IsValueNode<FuncGraph>(tuple_inputs[i])) {
          func_graphs.emplace_back(GetValueNode<FuncGraphPtr>(tuple_inputs[i]));
        }
      }
    } else {
      MS_LOG(EXCEPTION) << "Unable to identify call node" << node->DebugString();
    }
  } else if (call_inputs[0]->isa<ValueNode>() && IsValueNode<FuncGraph>(call_inputs[0])) {
    // Call node that the first input is a funcgraph value node.
    func_graphs.emplace_back(GetValueNode<FuncGraphPtr>(call_inputs[0]));
  } else {
    MS_LOG(EXCEPTION) << "Unable to identify call node" << node->DebugString();
  }
  return func_graphs;
}

// Get all possible output nodes of FuncGraph, if the output is a call node,
// get the output node of the funcgraph corresponding to the call node.
std::vector<AnfNodePtr> GetFuncGraphOutput(const FuncGraphPtr &func_graph, std::vector<AnfNodePtr> *call_nodes) {
  std::vector<AnfNodePtr> outputs;
  auto output = func_graph->output();
  auto real_output = AnfAlgo::VisitKernelWithReturnType(output, 0);

  if (find((*call_nodes).begin(), (*call_nodes).end(), real_output.first) != (*call_nodes).end()) {
    return outputs;
  }

  if (!IsCallNode(real_output.first)) {
    outputs.push_back(real_output.first);
    return outputs;
  }

  // If the output is a call node, get the output node of the funcgraph corresponding to the call node.
  (*call_nodes).push_back(real_output.first);
  std::vector<FuncGraphPtr> func_graphs = GetFuncGraphbyCallNode(real_output.first->cast<CNodePtr>());
  for (const auto &graph : func_graphs) {
    auto single_outputs = GetFuncGraphOutput(graph, call_nodes);
    outputs.insert(outputs.end(), single_outputs.begin(), single_outputs.end());
  }
  return outputs;
}

std::vector<AnfNodePtr> GetAllBranchOutputs(const FuncGraphPtr &func_graph) {
  std::vector<AnfNodePtr> call_nodes;
  return GetFuncGraphOutput(func_graph, &call_nodes);
}

void ControlNodeParser::Parse(const std::vector<AnfNodePtr> &control_nodes,
                              const KernelGraphExternInput &kernel_graph_inputs) {
  return;
}
}  // namespace runtime
}  // namespace mindspore
