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

#include "frontend/optimizer/irpass/transform_prim_to_funcgraph.h"
#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/anf_visitor.h"

namespace mindspore {
namespace opt {
namespace irpass {
AnfNodePtr TransformPrimToFuncGraph::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  const auto &prim = GetCNodePrimitive(node);
  if (prim == nullptr) {
    MS_LOG(DEBUG) << "Node is not a cnode with primitive. node: " << node->DebugString() << ".";
    return nullptr;
  }

  if (!prim->HasAttr("__metamorphosis__")) {
    MS_LOG(DEUBG) << "Primitive " << prim->ToString() << " has no attr __metamorphosis__.";
    return nullptr;
  }

  auto fn = prim->GetAttr("__metamorphosis__");
  if (fn == nullptr) {
    MS_LOG(ERROR) << "Get attr from " << prim->ToString() << " failed.";
    return nullptr;
  }

  auto fg = GetValue<FuncGraphPtr>(fn);
  if (fg == nullptr) {
    MS_LOG(DEBUG) << "Primitive " << prim->ToString() << "'s attr __metamorphosis__ is not a FuncGraph.";
    return nullptr;
  }

  fg->set_flag(mindspore::kFuncGraphFlagReAutoMonad, true);
  fg->set_flag(mindspore::kFuncGraphFlagBackPropEntry, true);

  const auto cnode = node->cast<CNodePtr>();
  AnfNodePtrList inputs = {NewValueNode(fn)};
  std::transform(cnode->inputs()->cbegin() + 1, conde->inputs()->cend(), std::back_inserter(inputs),
                 [](const AnfNodePtr &n) { return n; });

  const auto func_graph = node->func_graph();
  func_graph->manager()->Replace(cnode->input(0), NewValueNode(fg));

  return nullptr;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
