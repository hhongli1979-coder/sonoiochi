/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_SYMBOL_RESOLVER_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_SYMBOL_RESOLVER_H_

#include <string>
#include <memory>
#include <vector>

#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "ir/pattern_matcher.h"
#include "pipeline/jit/parse/data_converter.h"
#include "pipeline/jit/parse/python_adapter.h"
#include "pipeline/jit/parse/parse_base.h"

namespace mindspore {
namespace opt {
namespace irpass {
const char PARSE_SUPER_NAME[] = "namespace";

// {prim::kPrimGetAttr, {prim::kPrimResolve, namespace, symbol}, attr}
// {prim::kPrimGetAttr, namespace, attr}
// {prim::kPrimGetAttr, bool, attr}
// {prim::kPrimResolve, namespace, symbol}
class ResolverGetAttrAndResolve : public OptimizerCaller {
 public:
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override {
    PatternNode<AnfNodePtr> inner_node, attr_node;
    auto GetAttrLambda = [&node, &inner_node, &attr_node, &optimizer]() -> AnfNodePtr {
      auto inner = inner_node.GetNode(node);
      auto attr = attr_node.GetNode(node);
      if (IsPrimitiveCNode(inner, prim::kPrimResolve)) {
        // {prim::kPrimGetAttr, {prim::kPrimResolve, namespace, symbol}, attr}
        constexpr size_t namespace_index = 1;
        constexpr size_t symbol_index = 2;
        auto resolve_node = inner->cast<CNodePtr>();
        auto ns = GetValueNode<parse::NameSpacePtr>(resolve_node->input(namespace_index));
        auto sym = GetValueNode<parse::SymbolPtr>(resolve_node->input(symbol_index));
        // deal with the case of getting attr from a class member
        // and avoid the case of getting attr from self (the result of ParseSuper)
        if (ns != nullptr && sym != nullptr && ns->module() == parse::RESOLVE_NAMESPACE_NAME_CLASS_MEMBER &&
            sym->symbol() != PARSE_SUPER_NAME) {
          return parse::ResolveCellwithAttr(optimizer->manager(), ns, sym, inner, attr);
        }
      } else if (IsValueNode<parse::NameSpace>(inner)) {
        // {prim::kPrimGetAttr, namespace, attr}
        auto ns = GetValueNode<parse::NameSpacePtr>(inner);
        auto str = GetValue<std::string>(GetValueNode(attr));
        parse::SymbolPtr sym = std::make_shared<parse::Symbol>(str);
        return parse::ResolveSymbol(optimizer->manager(), ns, sym, node);
      } else if (IsValueNode<BoolImm>(inner)) {
        // {prim::kPrimGetAttr, bool, attr}
        return inner;
      }
      return nullptr;
    };

    PatternNode<AnfNodePtr> ns_node, sym_node;
    auto ResolveLambda = [&node, &ns_node, &sym_node, &optimizer]() -> AnfNodePtr {
      // {prim::kPrimResolve, namespace, symbol}
      auto ns = GetValueNode<parse::NameSpacePtr>(ns_node.GetNode(node));
      auto sym = GetValueNode<parse::SymbolPtr>(sym_node.GetNode(node));
      // Do not resolve when there are nodes matching {prim::kPrimGetAttr, {prim::kPrimResolve, Ns, Sym}, attr_node}.
      if (ns->module() == parse::RESOLVE_NAMESPACE_NAME_CLASS_MEMBER && sym->symbol() != PARSE_SUPER_NAME) {
        auto manager = optimizer->manager();
        MS_EXCEPTION_IF_NULL(manager);
        auto &node_users = manager->node_users();
        auto users_iterator = node_users.find(node);
        if (users_iterator == node_users.end()) {
          return nullptr;
        }
        auto users = users_iterator->second;
        for (auto &use : users) {
          auto use_node = use.first;
          if (use_node != nullptr && IsPrimitiveCNode(use_node, prim::kPrimGetAttr)) {
            return nullptr;
          }
        }
      }
      return parse::ResolveSymbol(optimizer->manager(), ns, sym, node);
    };

    // Both patterns can handle nodes matching {prim::kPrimResolve, ns_node, sym_node} and need to be put together.
    MATCH_REPLACE_LAMBDA_IF(node, PPrimitive(prim::kPrimGetAttr, inner_node, attr_node), GetAttrLambda,
                            attr_node.CheckFunc(IsValueNode<StringImm>, node));
    MATCH_REPLACE_LAMBDA_IF(
      node, PPrimitive(prim::kPrimResolve, ns_node, sym_node), ResolveLambda,
      ns_node.CheckFunc(IsValueNode<parse::NameSpace>, node) && sym_node.CheckFunc(IsValueNode<parse::Symbol>, node));
    return nullptr;
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_SYMBOL_RESOLVER_H_
