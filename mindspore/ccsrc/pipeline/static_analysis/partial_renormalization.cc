/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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
#include "pipeline/static_analysis/partial_renormalization.h"
#include <algorithm>

#include "debug/info.h"
#include "ir/base.h"
#include "ir/manager.h"
#include "ir/meta_func_graph.h"
#include "pipeline/static_analysis/abstract_value.h"
#include "pipeline/static_analysis/analysis_context.h"
#include "pipeline/static_analysis/program_specialize.h"
#include "operator/ops.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace abstract {
void PartialRenormalization::Renormalize() {
  auto tracked_nodes = func_graph_manager()->conditional_tracked_nodes();
  auto &node_users = func_graph_manager()->node_users();
  OrderedSet<AnfNodePtr> todo_nodes;
  for (auto &node : tracked_nodes) {
    auto &users = node_users[node];
    for (auto &user : users) {
      if (!user.first->isa<CNode>()) {
        MS_LOG(EXCEPTION) << "Should be CNode, but " << user.first->ToString();
      }
      if (user.second == 0) {
        user.first->set_abstract(nullptr);
        tracked_nodes.insert(user.first);
        MS_LOG(DEBUG) << "track node user: " << user.first.get() << ", " << user.first->DebugString() << " by node "
                      << node.get() << node->DebugString();
      }
    }
    MS_LOG(DEBUG) << "Todo node: " << node->DebugString();
    todo_nodes.insert(node);
  }
  for (auto &node : todo_nodes) {
    MS_LOG(DEBUG) << "partial_renorm analysis node: " << node.get() << ", " << node->DebugString();
    auto config = MakeConfig(node, AnalysisContext::FreeContext());
    auto evaled_value = GetEvaluatedValue(config);
    MS_EXCEPTION_IF_NULL(evaled_value);
    node->set_abstract(evaled_value->abstract());
    if (node->isa<CNode>()) {
      auto &inputs = node->cast<CNodePtr>()->inputs();
      for (auto &inp : inputs) {
        if (inp->abstract() == nullptr) {
          auto inp_config = MakeConfig(inp, AnalysisContext::FreeContext());
          auto inp_evaled_value = GetEvaluatedValue(inp_config);
          MS_EXCEPTION_IF_NULL(inp_evaled_value);
          inp->set_abstract(inp_evaled_value->abstract());
        }
      }
    }
  }

  for (auto &node : todo_nodes) {
    MS_LOG(DEBUG) << "partial_renorm specialize node: " << node.get() << ", " << node->DebugString();
    auto config = MakeConfig(node, AnalysisContext::FreeContext());
    auto evaled_value = GetEvaluatedValue(config);
    MS_EXCEPTION_IF_NULL(evaled_value);
    auto attrs = evaled_value->attribute();
    if (attrs != nullptr) {
      for (auto &item : *attrs) {
        MS_LOG(DEBUG) << "Node " << node->DebugString() << "with attr name: " << item.first << ", value "
                      << item.second->ToString();
      }
    }
    AnfNodePtr replaced_node = BuildReplacedNode(shared_from_this(), config, node->abstract(), attrs);
    if (replaced_node != node) {
      MS_LOG(DEBUG) << "partial_renorm build possible vaule node, origin node: " << node->DebugString()
                    << ", replaced_node:  " << replaced_node->DebugString();
      func_graph_manager()->Replace(node, replaced_node);
      continue;
    }
    if (node->isa<CNode>()) {
      auto &inputs = node->cast<CNodePtr>()->inputs();
      auto &inp0 = inputs[0];
      auto inp0_func = GetValueNode<MetaFuncGraphPtr>(inp0);
      if (inp0_func != nullptr || inp0->abstract()->isa<PrimitiveAbstractClosure>()) {
        AbstractBasePtrList args_spec;
        (void)std::transform(inputs.begin() + 1, inputs.end(), std::back_inserter(args_spec),
                             [](const AnfNodePtr &inp) -> AbstractBasePtr { return inp->abstract(); });
        auto inp0_abs_func = inputs[0]->abstract()->cast<AbstractFunctionPtr>();
        auto specialized_node =
          BuildSpecializedNode(shared_from_this(), inp0, inp0_abs_func, args_spec, node->abstract());
        MS_LOG(DEBUG) << "partial_renorm specialize node: " << inp0.get() << ", " << inp0->DebugString() << ", with "
                      << specialized_node.get() << ", " << specialized_node->ToString();
        func_graph_manager()->Replace(inp0, specialized_node);
      }
    }
  }
  func_graph_manager()->conditional_tracked_nodes_->Clear();
}
}  // namespace abstract
}  // namespace mindspore
