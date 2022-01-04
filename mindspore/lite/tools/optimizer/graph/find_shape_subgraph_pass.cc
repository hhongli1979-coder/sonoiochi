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

#include "tools/optimizer/graph/find_shape_subgraph_pass.h"
#include <memory>
#include <queue>
#include "ops/op_utils.h"
#include "tools/common/func_graph_subgraph.h"

using mindspore::lite::SubGraph;
using mindspore::lite::SubGraphPtr;

namespace mindspore::opt {
namespace {
std::set<CNodePtr> FindAllShapeNodes(const std::vector<AnfNodePtr> &node_list) {
  std::set<CNodePtr> shape_cnodes;
  for (const auto &node : node_list) {
    if (node == nullptr || !utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto cnode = utils::cast<CNodePtr>(node);
    MS_ASSERT(cnode != nullptr);
    if (!CheckPrimitiveType(cnode, prim::kPrimShape)) {
      continue;
    }
    shape_cnodes.insert(cnode);
  }
  return shape_cnodes;
}

void MergeSubGraphs(std::map<CNodePtr, SubGraphPtr> *sub_graphs) {
  MS_ASSERT(sub_graphs != nullptr);
  bool changed = false;
  do {
    changed = false;
    for (auto iter1 = sub_graphs->begin(); iter1 != sub_graphs->end() && !changed; iter1++) {
      auto subgraph1 = iter1->second;
      for (auto iter2 = sub_graphs->begin(); iter2 != sub_graphs->end(); iter2++) {
        auto subgraph2 = iter2->second;
        if (subgraph1->MergeSubGraph(subgraph2)) {
          sub_graphs->erase(iter2);
          changed = true;
          break;
        }
      }
    }
  } while (changed);
}
}  // namespace

bool FindShapeSubGraphPass::Run(const FuncGraphPtr &func_graph) {
  if (func_graph == nullptr || func_graph->manager() == nullptr) {
    return false;
  }
  auto manager = func_graph->manager();
  auto node_list = TopoSort(func_graph->get_return());
  // find all shape node as head_node of subgraphs
  auto shape_cnodes = FindAllShapeNodes(node_list);
  std::map<CNodePtr, SubGraphPtr> sub_graphs;
  // find origin subgraphs
  for (const auto &shape_cnode : shape_cnodes) {
    std::set<CNodePtr> head_nodes = {shape_cnode};
    sub_graphs[shape_cnode] =
      std::make_shared<SubGraph>(func_graph, shape_cnode->fullname_with_scope() + "/subgraph", head_nodes);
  }

  MergeSubGraphs(&sub_graphs);

  auto ret = sub_graphs.begin()->second->ApplySubGraph();
  if (ret != RET_OK) {
    MS_LOG(DEBUG) << "Apply subgraph failed";
    return false;
  }
  return true;
}
}  // namespace mindspore::opt
