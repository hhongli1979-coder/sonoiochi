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

#include "scheduler/manager/graph_split.h"
#include <utility>
#include "frontend/parallel/pipeline_transformer/pipeline_transformer.h"
#include "vm/transform.h"

namespace mindspore {
namespace scheduler {
namespace {
bool IsNonlinearOps(const AnfNodePtr &node) {
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  auto &inputs = cnode->inputs();
  if (inputs.empty()) {
    MS_LOG(EXCEPTION) << "inputs is empty, node: " << cnode->fullname_with_scope();
  }
  AnfNodePtr fn = inputs.front();
  MS_EXCEPTION_IF_NULL(fn);
  if (!IsValueNode<Primitive>(fn)) {
    return true;
  }
  auto fn_prim = GetValueNode<PrimitivePtr>(fn);
  MS_EXCEPTION_IF_NULL(fn_prim);

  const auto &cut_list = compile::GetMsNonlinearOps();
  auto iter = std::find_if(cut_list.begin(), cut_list.end(),
                           [&](const PrimitivePtr &prim) { return prim->name() == fn_prim->name(); });
  return iter != cut_list.end();
}
}  // namespace

std::map<std::string, FuncGraphPtr> SimpleGraphSplit::SplitGraph(const ResourcePtr &res) {
  // temp code, split the func graph into single op sub_graph
  // eg: [a -> b] ==> [a]-->[b]
  MS_LOG(DEBUG) << "split graph";
  std::map<std::string, FuncGraphPtr> sub_graphs;
  auto graph = res->func_graph();
  AnfNodePtrList nodes = TopoSort(graph->get_return());

  AnfNodePtrList inputs;
  AnfNodePtrList outputs;
  const std::string name = "graph_";
  for (const auto &node : nodes) {
    if (node->isa<CNode>() && !IsNonlinearOps(node)) {
      FuncGraphPtr fg;
      std::tie(fg, inputs, outputs) = compile::TransformSegmentToAnfGraph({node});
      MS_EXCEPTION_IF_NULL(fg);
      sub_graphs.emplace(std::make_pair(name + node->fullname_with_scope(), fg));
      FuncGraphManagerPtr mng = Manage(fg);
      fg->set_manager(mng);
      fg->DumpCNodeList();
    }
  }
  return sub_graphs;
}

std::map<std::string, FuncGraphPtr> OptimizeGraphSplit::SplitGraph(const ResourcePtr &res) {
  // todo: yangjie
  std::map<std::string, FuncGraphPtr> sub_graphs;
  return sub_graphs;
}

}  // namespace scheduler
}  // namespace mindspore
