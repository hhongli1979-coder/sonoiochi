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

#include "frontend/optimizer/irpass/morph.h"

#include <algorithm>

#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/anf_visitor.h"

namespace mindspore {
namespace opt {
namespace irpass {
AnfNodePtr Morph::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  const auto &prim = GetCNodePrimitive(node);
  if (prim == nullptr) {
    MS_LOG(DEBUG) << "Node is not a cnode with primitive. node: " << node->DebugString() << ".";
    return nullptr;
  }

  auto fn = prim->GetAttr("__metamorphosis__");
  MS_EXCEPTION_IF_NULL(fn);

  auto fg = GetValue<FuncGraphPtr>(fn);
  MS_EXCEPTION_IF_NULL(fg);

  bool has_recompute_scope =
    (node->scope() != nullptr && node->scope()->name().compare(0, strlen(kAttrRecompute), kAttrRecompute) == 0);
  if (has_recompute_scope) {
    parse::UpdateRecomputeScope(fg);
  }

  fg->set_flag(mindspore::kFuncGraphFlagReAutoMonad, true);

  const auto cnode = node->cast<CNodePtr>();

  const size_t fg_param_size = fg->parameters().size();
  for (auto iter = cnode->inputs().cbegin() + 1 + fg_param_size; iter != cnode->inputs().cend(); ++iter) {
    auto param = fg->add_parameter();
    param->set_abstract((*iter)->abstract());
  }

  AnfNodePtrList inputs = {NewValueNode(fn)};
  std::transform(cnode->inputs().cbegin() + 1, cnode->inputs().cend(), std::back_inserter(inputs),
                 [](const AnfNodePtr &n) { return n; });

  const auto func_graph = node->func_graph();
  return func_graph->NewCNode(inputs);
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
