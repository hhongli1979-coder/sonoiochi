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
#include "backend/optimizer/graph_kernel/remove_getitem_depend.h"

#include <algorithm>
#include <vector>
#include <string>

#include "base/core_ops.h"
#include "backend/optimizer/common/helper.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/optimizer/graph_kernel/graph_kernel_helper.h"

namespace mindspore {
namespace opt {
namespace {
bool RmGetitemDepend(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  auto todos = TopoSort(func_graph->get_return());

  auto changed = false;
  for (const auto &n : todos) {
    auto cnode = n->cast<CNodePtr>();
    if (cnode == nullptr) continue;
    auto cnode_name = AnfAlgo::GetCNodeName(cnode);

    // getitem has multiuser
    if (cnode_name != "tuple_getitem") continue;
    auto users = mng->node_users()[cnode];
    if (users.size() == 1) continue;

    // users include depend, and the edge to depend is not in datalink
    AnfNodePtr depend = nullptr;
    for (auto user : users) {
      auto user_name = AnfAlgo::GetCNodePrimitive(user.first)->name();
      if (user_name == "Depend" && user.second == kRealInputIndexInDepend &&
          !HasDataUser(mng->node_users()[user.first], mng)) {
        depend = user.first;
        break;
      }
    }
    if (depend == nullptr) continue;

    // break getitem--depend
    for (auto user : users) {
      if (AnfAlgo::GetCNodePrimitive(user.first) == nullptr) continue;
      if (depend->cast<CNodePtr>()->input(kDependAttachNodeIndex) != user.first) continue;
      changed = true;
      mng->Replace(depend, user.first);
      break;
    }
  }
  return changed;
}

}  // namespace

bool RemoveGetitemDepend::Run(const FuncGraphPtr &func_graph) {
  auto mng = func_graph->manager();
  if (mng == nullptr) {
    mng = Manage(func_graph, true);
    func_graph->set_manager(mng);
  }
  auto res = RmGetitemDepend(func_graph);
  return res;
}
}  // namespace opt
}  // namespace mindspore
