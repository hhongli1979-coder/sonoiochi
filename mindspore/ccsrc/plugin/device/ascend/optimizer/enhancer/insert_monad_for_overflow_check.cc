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

#include "plugin/device/ascend/optimizer/enhancer/insert_monad_for_overflow_check.h"
#include "include/common/utils/utils.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
constexpr auto kOverflowGroupStart = "overflow_group_start";
constexpr auto kOverflowGroupEnd = "overflow_group_end";
}  // namespace
bool InsertMonadForOverflowCheck::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  bool changed = false;
  std::vector<AnfNodePtr> node_list = TopoSort(func_graph->get_return());
  std::vector<AnfNodePtr> overflow_nodes;
  for (auto node : node_list) {
    if (!common::AnfAlgo::GetBooleanAttr(utils::cast<CNodePtr>(node), kOverflowGroupStart) &&
        !common::AnfAlgo::GetBooleanAttr(utils::cast<CNodePtr>(node), kOverflowGroupEnd)) {
      continue;
    }
    MS_LOG(WARNING) << "xsu overflow_nodes: " << node->DebugString();
    overflow_nodes.emplace_back(node);
  }
  if (overflow_nodes.empty()) {
    return changed;
  }
  AnfNodePtr overflow_group_end_node = nullptr;
  // auto monad = static_cast<session::KernelGraph *>(func_graph.get())->NewValueNode(kUMonad->ToAbstract(), kUMonad);
  for (auto node : overflow_nodes) {
    if (common::AnfAlgo::GetBooleanAttr(utils::cast<CNodePtr>(node), kOverflowGroupStart)) {
      if (overflow_group_end_node == nullptr) {
        continue;
      }
      auto depend = NewValueNode(prim::kPrimDepend);
      auto depend_cnode = func_graph->NewCNode({depend, node, overflow_group_end_node});
      depend_cnode->set_abstract(node->abstract());
      common::AnfAlgo::SetNodeAttr("debug_attr", MakeValue(true), depend_cnode);
      changed = true;
    } else {
      overflow_group_end_node = node;
    }
  }
  return changed;
}

AnfNodePtr InsertMonadForOverflowCheck::UpdateState(const FuncGraphPtr func_graph, const AnfNodePtr &state,
                                                    const AnfNodePtr &input) {
  auto update_state = NewValueNode(prim::kPrimUpdateState);
  auto update_state_cnode = func_graph->NewCNode({update_state, state, input});
  update_state_cnode->set_abstract(state->abstract());
  return update_state_cnode;
}
}  // namespace opt
}  // namespace mindspore
