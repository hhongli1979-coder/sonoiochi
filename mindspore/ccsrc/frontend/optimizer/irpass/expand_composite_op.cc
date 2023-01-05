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

#include "frontend/optimizer/irpass/expand_composite_op.h"

#include <vector>
#include <string>
#include <regex>

#include "ir/func_graph_cloner.h"
#include "pipeline/pynative/composite/composite_expander.h"

namespace mindspore {
namespace opt {
namespace irpass {
std::vector<std::string> parse_str(const std::string &s) {
  std::regex delimiters(",");
  std::vector<std::string> strs(std::sregex_token_iterator(s.begin(), s.end(), delimiters, -1),
                                std::sregex_token_iterator());
  return strs;
}

bool ExpandCompositeOp::operator()(const FuncGraphPtr &func_graph, const OptimizerPtr &optimizer) {
  auto mng = optimizer->manager();

  AnfNodePtr return_node = func_graph->get_return();
  MS_EXCEPTION_IF_NULL(return_node);
  std::vector<AnfNodePtr> all_nodes = TopoSort(return_node);
  bool ret = false;
  auto enable_inline_ops = parse_str(common::GetEnv("Inline_Composite_Ops"));
  auto can_inline = [&enable_inline_ops](const PrimitivePtr &primitive) {
    return std::find(enable_inline_ops.begin(), enable_inline_ops.end(), primitive->name()) != enable_inline_ops.end();
  };

  for (auto &node : all_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    if (!node->isa<CNode>()) {
      continue;
    }
    auto primitive = GetCNodePrimitive(node);
    if (!primitive || !can_inline(primitive)) {
      continue;
    }
    FuncGraphPtr expand_fg = nullptr;
    if (primitive->HasAttr(expander::composite::kCompFuncGraph)) {
      expand_fg = primitive->GetAttr(expander::composite::kCompFuncGraph)->cast<FuncGraphPtr>();
    }
    if (expand_fg == nullptr) {
      auto expand_node = TryExpandCompositeNode(node);
      if (expand_node != nullptr) {
        expand_fg = GetCNodeFuncGraph(expand_node);
      }
    }
    if (expand_fg != nullptr) {
      auto cnode = node->cast<CNodePtr>();
      AnfNodePtrList inp(cnode->inputs().begin() + 1, cnode->inputs().end());
      auto out = InlineClone(expand_fg, cnode->func_graph(), inp, cnode->input(0)->scope());
      (void)mng->Replace(node, out);
      ret = true;
    }
  }
  return ret;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
