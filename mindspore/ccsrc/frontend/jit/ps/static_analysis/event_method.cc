/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "frontend/jit/ps/static_analysis/event_method.h"

#include <vector>
#include <string>
#include "mindspore/ops/op_def/framework_ops.h"
#include "utils/anf_utils.h"
#include "ir/graph_utils.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "include/common/utils/anfalgo.h"
#include "frontend/jit/ps/debug/trace.h"

namespace mindspore {
namespace pipeline {
bool EventMethod(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto all_nodes = TopoSort(func_graph->get_return(), SuccDeeperSimple, AlwaysInclude);
  for (auto node : all_nodes) {
    if (!node->isa<CNode>()) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto node_abs = cnode->abstract();
    if (node_abs != nullptr && node_abs->isa<abstract::AbstractEvent>()) {
      auto event_abs = node_abs->cast<abstract::AbstractEventPtr>();
      MS_EXCEPTION_IF_NULL(event_abs);
      auto event_id = event_abs->event_id();
      cnode->AddAttr(kAttrEventId, MakeValue(static_cast<uint32_t>(event_id)));
    }
  }
  return false;
}
}  // namespace pipeline
}  // namespace mindspore
