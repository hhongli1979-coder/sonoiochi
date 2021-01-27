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

#include "backend/optimizer/ascend/enhancer/insert_control_depend_for_all_gather.h"
#include <memory>
#include <map>
#include "utils/utils.h"
#include "backend/optimizer/ascend/ascend_helper.h"
#include "backend/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
bool RunOpInsertControlDepend::Run(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  bool changed = false;
  std::vector<AnfNodePtr> node_list = TopoSort(graph->get_return());
  // std::vector<AnfNodePtr> all_gather_node;
  std::map<int64_t, AnfNodePtr> all_gather_node;
  for (auto &node : node_list) {
    MS_EXCEPTION_IF_NULL(node);
    if (!node->cast<CNodePtr>() || !AnfAlgo::IsRealKernel(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (AnfAlgo::GetCNodeName(cnode) == kAllGatherOpName && AnfAlgo::HasNodeAttr(kAttrFusion, cnode) &&
        AnfAlgo::GetNodeAttr<int64_t>(cnode, kAttrFusion) > 0) {
      all_gather_node[AnfAlgo::GetNodeAttr<int64_t>(cnode, kAttrFusion)] = node;
    }
  }
  std::vector<AnfNodePtr> control_depend = {NewValueNode(prim::kPrimMakeTuple)};
  auto iter = all_gather_node.begin();
  for (int64_t i = 0; i < SizeToInt(all_gather_node.size()) - 1; ++i) {
    auto current_node = iter->second;
    auto next_node = (++iter)->second;
    std::vector<AnfNodePtr> inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimControlDepend->name())),
                                      current_node, next_node};
    auto control_depend_node = graph->NewCNode(inputs);
    control_depend.push_back(control_depend_node);
  }
  if (control_depend.size() > 1) {
    auto make_tuple = graph->NewCNode(control_depend);
    auto return_node = graph->get_return();
    auto return_cnode = return_node->cast<CNodePtr>();
    std::vector<AnfNodePtr> inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                      AnfAlgo::GetInputNode(return_cnode, 0), make_tuple};
    auto depend_node = graph->NewCNode(inputs);
    depend_node->set_abstract(AnfAlgo::GetInputNode(return_cnode, 0)->abstract());
    AnfAlgo::SetNodeInput(return_cnode, depend_node, 0);
    changed = true;
  }

  return changed;
}
}  // namespace opt
}  // namespace mindspore
