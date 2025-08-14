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
#include <map>
#include <string>

#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/anf_visitor.h"
#include "ir/anf.h"
#include "ir/value.h"

namespace mindspore {
namespace opt {
namespace irpass {

namespace {

void AddMonadParameterForFuncGraph(const FuncGraphPtr &fg, size_t target_fg_param_size, size_t cnode_monad_size) {
  for (size_t idx = 0; idx < cnode_monad_size; ++idx) {
    if (fg->parameters().size() < target_fg_param_size - 1) {
      (void)fg->add_parameter();
    }
  }
}

}  // namespace

AnfNodePtr Morph::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  const auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);

  auto fn = cnode->GetAttr("__metamorphosis__");
  if (fn == nullptr) {
    return nullptr;
  }
  cnode->EraseAttr("__metamorphosis__");

  auto fg = GetValue<FuncGraphPtr>(fn);
  MS_EXCEPTION_IF_NULL(fg);

  bool has_recompute_scope =
    (node->scope() != nullptr && node->scope()->name().compare(0, strlen(kAttrRecompute), kAttrRecompute) == 0);
  if (has_recompute_scope) {
    parse::UpdateRecomputeScope(fg);
  }

  fg->set_flag(mindspore::kFuncGraphFlagReAutoMonad, true);

  size_t start_of_monad = 1;
  for (; start_of_monad < cnode->size(); ++start_of_monad) {
    const auto &input = cnode->input(start_of_monad);
    if (IsMonad(input)) {
      break;
    }
  }

  const size_t input_size_without_monad = start_of_monad - 1;
  const size_t param_size_without_monad = fg->parameters().size();
  if (input_size_without_monad > param_size_without_monad) {
    MS_LOG(EXCEPTION) << "Too many inputs of cnode: " << cnode->DebugString() << ", max input size is "
                      << param_size_without_monad << ", but got " << input_size_without_monad;
  }

  cnode->set_input(0, NewValueNode(fg));

  // Add monad parameters for funcgraph
  AddMonadParameterForFuncGraph(fg, cnode->size(), cnode->size() - start_of_monad);

  return cnode;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
