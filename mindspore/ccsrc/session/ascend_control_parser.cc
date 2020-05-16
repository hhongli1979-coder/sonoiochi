/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "session/ascend_control_parser.h"
#include "session/anf_runtime_algorithm.h"

namespace mindspore {
namespace session {

static KernelGraphPtr NewKernelGraph(uint32_t graph_id) {
  auto graph = std::make_shared<KernelGraph>();
  graph->set_graph_id(graph_id);
  return graph;
}

NotNull<KernelGraphPtr> AscendControlParser::ConstructKernelGraph(
  NotNull<const FuncGraphPtr &> func_graph, uint32_t start_graph_id,
  NotNull<std::map<FuncGraphPtr, KernelGraphPtr> *> memo) {
  if (memo->find(func_graph) != memo->end()) {
    MS_LOG(INFO) << "FuncGraph: " << func_graph->ToString() << " has been transformed to KernelGraph.";
    return NOT_NULL((*memo)[func_graph]);
  }
  auto node_list = TopoSort(func_graph->get_return());
  auto graph = NewKernelGraph(start_graph_id);
  (*memo)[func_graph] = graph;
  MS_LOG(INFO) << "Create graph: " << graph->graph_id();

  for (const auto &node : node_list) {
    MS_EXCEPTION_IF_NULL(node);
    MS_LOG(DEBUG) << "Start create new cnode, node = " << node->DebugString();
    if (!node->isa<CNode>()) {
      MS_LOG(DEBUG) << "Node " << node->DebugString() << " is not CNode";
      continue;
    } else {
      auto cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);

      // recurse control ops: call, partial
      auto attr_input = cnode->input(kAnfPrimitiveIndex);
      MS_EXCEPTION_IF_NULL(attr_input);
      if (IsValueNode<FuncGraph>(attr_input)) {
        // recurse call subgraph
        auto sub_func_graph = AnfAlgo::GetValueNodeFuncGraph(attr_input);
        ConstructKernelGraph(NOT_NULL(sub_func_graph), start_graph_id + 1, memo);
      } else if (IsValueNode<Primitive>(attr_input)) {
        auto prim = GetCNodePrimitive(node);
        MS_EXCEPTION_IF_NULL(prim);
        if (prim->name() == kPartialOpName) {
          // recurse partial subgraph
          auto func_graph_node = cnode->input(kAnfPartialFuncGraphIndex);
          MS_EXCEPTION_IF_NULL(func_graph_node);
          auto sub_func_graph = AnfAlgo::GetValueNodeFuncGraph(func_graph_node);
          ConstructKernelGraph(NOT_NULL(sub_func_graph), start_graph_id + 1, memo);
        }
      }

      // create a new cnode object
      CNodePtr new_cnode = graph->CreateNewCNode(NOT_NULL(cnode), memo);
      new_cnode->set_abstract(cnode->abstract());
      new_cnode->set_scope(cnode->scope());
      graph->FrontBackendlMapAdd(node, new_cnode);

      // set original return to kernel_graph
      if (IsPrimitive(new_cnode->input(kAnfPrimitiveIndex), prim::kPrimReturn)) {
        graph->set_return(new_cnode);
      }
    }
  }

  graph->SetExecOrderByDefault();
  return NOT_NULL(graph);
}

}  // namespace session
}  // namespace mindspore
