/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "frontend/optimizer/merge_effect_depend.h"

#include <vector>
#include <list>
#include <utility>
#include <memory>
#include <algorithm>

#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
// Eliminate useless depend node, which only contain Parameters
void EliminateDependNode(const FuncGraphPtr &graph) {
  // MS_LOG(ERROR) << "EliminateDependNode start.";
  MS_EXCEPTION_IF_NULL(graph);
  bool is_depend_change = false;
  do {
    is_depend_change = false;
    for (const auto &node : graph->nodes()) {
      MS_LOG(ERROR) << "Node: " << node->ToString() << " start.";
      if (!node->isa<CNode>() || !IsPrimitiveCNode(node, prim::kPrimDepend)) {
        MS_LOG(ERROR) << "Node: " << node->ToString() << " is not kPrimDepend.";
        continue;
      }
      auto depend_cnode = node->cast<CNodePtr>();
      if (depend_cnode->size() < 2) {
        MS_LOG(ERROR) << "Depend size: " << depend_cnode->size();
        continue;
      }
      std::vector<AnfNodePtr> inputs{NewValueNode(prim::kPrimDepend), depend_cnode->input(1)};
      for (size_t i = 2; i < depend_cnode->size(); i++) {
        auto input = depend_cnode->input(i);
        MS_LOG(ERROR) << "Input[" << i << "]: " << input->ToString();
        if (IsPrimitiveCNode(input, prim::kPrimMakeTuple) || IsPrimitiveCNode(input, prim::kPrimDepend)) {
          MS_LOG(ERROR) << "Find make_tuple or depend.";
          auto pre_cnode = input->cast<CNodePtr>();
          bool is_parameter_tuple = true;
          for (size_t j = 1; j < pre_cnode->size(); j++) {
            auto pre_input = pre_cnode->input(j);
            MS_LOG(ERROR) << "PreInput[" << j << "]: " << pre_input->ToString();
            if (!pre_input->isa<Parameter>()) {
              is_parameter_tuple = false;
              break;
            }
          }
          if (is_parameter_tuple) {
            is_depend_change = true;
            MS_LOG(ERROR) << "Input node is parameter tuple, pass!";
          } else {
            inputs.emplace_back(input);
          }
        } else if (input->isa<Parameter>()) {
          is_depend_change = true;
          MS_LOG(ERROR) << "Input node is parameter, pass!";
        } else {
          inputs.emplace_back(input);
        }
      }
      if (is_depend_change) {
        MS_LOG(ERROR) << "Replace depend node.";
        auto new_input = graph->NewCNode(inputs);
        auto manager = graph->manager();
        MS_EXCEPTION_IF_NULL(manager);
        MS_LOG(ERROR) << "Replace depend node 1." << new_input->DebugString();
        if (!manager->Replace(node, new_input)) {
          MS_LOG(EXCEPTION) << "Replace depend node failed";
        }
        MS_LOG(ERROR) << "Replace depend node 2.";
        break;
      }
    }
  } while (is_depend_change);
}

void DoMergeEffectDepend(const FuncGraphPtr &graph) {
  MS_LOG(ERROR) << "DoMergeEffectDepend start.";
  MS_EXCEPTION_IF_NULL(graph);
  bool is_merge_depend = false;
  do {
    is_merge_depend = false;
    for (const auto &node : graph->nodes()) {
      MS_LOG(ERROR) << "Node: " << node->ToString() << " start.";
      if (!node->isa<CNode>() || (!IsPrimitiveCNode(node, prim::kPrimDepend) &&
                                  !graph->HasEffect(node->cast<CNodePtr>(), kPrimHasMemEffect))) {
        MS_LOG(ERROR) << "Node: " << node->ToString() << " is not kPrimDepend.";
        continue;
      }
      auto depend_cnode = node->cast<CNodePtr>();
      if (depend_cnode->size() < 2) {
        MS_LOG(ERROR) << "Depend size: " << depend_cnode->size();
        continue;
      }
      std::vector<AnfNodePtr> inputs;
      for (size_t i = 0; i < depend_cnode->size(); i++) {
        auto input = depend_cnode->input(i);
        MS_LOG(ERROR) << "Input[" << i << "]: " << input->ToString();
        if (!input->isa<CNode>()) {
          inputs.emplace_back(input);
          continue;
        }
        if (IsPrimitiveCNode(input, prim::kPrimDepend)) {
          MS_LOG(ERROR) << "Input match: " << input->ToString();
          auto pre_depend_cnode = input->cast<CNodePtr>();
          if (pre_depend_cnode->size() == 2) {
            MS_LOG(ERROR) << "Match: " << input->ToString();
            is_merge_depend = true;
            inputs.emplace_back(pre_depend_cnode->input(1));
            continue;
          }
        }
        inputs.emplace_back(input);
      }
      if (is_merge_depend) {
        graph->set_flag(GRAPH_FLAG_EFFECT_PATIAL_ORDER, true);
        MS_LOG(ERROR) << "Replace depend node.";
        auto new_input = graph->NewCNode(inputs);
        auto manager = graph->manager();
        MS_EXCEPTION_IF_NULL(manager);
        if (!manager->Replace(node, new_input)) {
          MS_LOG(EXCEPTION) << "Replace depend node failed";
        }
        break;
      }
    }
  } while (is_merge_depend);
}

void MergeEffectDepend(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  EliminateDependNode(graph);
  DoMergeEffectDepend(graph);
}

void SignEffectFuncGraph(const FuncGraphPtr &graph) {
  MS_LOG(ERROR) << "SignEffectFuncGraph start.";
  MS_EXCEPTION_IF_NULL(graph);

  // Check subgraph has effect mode
  for (auto fg : graph->func_graphs_used_total()) {
    for (const auto &node : fg->nodes()) {
      if (!node->isa<CNode>() || IsPrimitiveCNode(node, prim::kPrimReturn)) {
        continue;
      }
      auto cnode = node->cast<CNodePtr>();
      if (fg->HasEffect(cnode, kPrimHasIOEffect)) {
        MS_LOG(ERROR) << "Meet a io effect node " << cnode->DebugString() << ".";
        fg->set_flag(kPrimHasIOEffect, true);
      } else if (fg->HasEffect(cnode, kPrimHasMemEffect)) {
        MS_LOG(ERROR) << "Meet a mem effect node " << cnode->DebugString() << ".";
        fg->set_flag(kPrimHasMemEffect, true);
      } else {
        MS_LOG(ERROR) << "Meet a normal node " << cnode->DebugString() << ".";
      }
    }
  }

  MS_LOG(ERROR) << "SignEffectFuncGraph end.";
}

void SignEffectDepend(const FuncGraphPtr &graph) {
  MS_LOG(ERROR) << "SignEffectDepend start.";
  MS_EXCEPTION_IF_NULL(graph);

  // Check subgraph has effect mode
  for (const auto &node : graph->nodes()) {
    if (!node->isa<CNode>() || !IsPrimitiveCNode(node, prim::kPrimDepend)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (graph->HasEffect(cnode, kDependHasIOEffect)) {
      MS_LOG(ERROR) << "Meet a effect depend " << cnode->DebugString() << ".";
    } else {
      MS_LOG(ERROR) << "Meet a normal depend " << cnode->DebugString() << ".";
    }
  }

  MS_LOG(ERROR) << "SignEffectDepend end.";
}
}  // namespace opt
}  // namespace mindspore
