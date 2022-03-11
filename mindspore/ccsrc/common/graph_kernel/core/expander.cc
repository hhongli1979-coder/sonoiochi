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

#include "common/graph_kernel/core/expander.h"

namespace mindspore::graphkernel {
FuncGraphPtr ExpandCNode(const AnfNodePtr &node, bool abstract, bool python) {
#if !defined(_WIN32) && !defined(_WIN64)
#ifdef ENABLE_AKG
  if (std::getenv("testpy")) {
    python = true;
  }
  MS_LOG(DEBUG) << "Expanding node: " << node->fullname_with_scope();
  auto expander = python ? GetPyExpander(node, abstract) : GetExpander(node, abstract);
  auto fg = expander->Run(node);
  auto res = fg ? "success" : "failed";
  MS_LOG(DEBUG) << "Expanding node " << res << " : " << node->fullname_with_scope();
  if (fg) return GetValueNode<FuncGraphPtr>(fg);
#endif
#endif
  return nullptr;
}

void InlineExpandFuncGraph(const AnfNodePtr &expanding_node, const FuncGraphPtr &expanded_graph) {
#if !defined(_WIN32) && !defined(_WIN64)
#ifdef ENABLE_AKG
  auto main_graph = expanding_node->func_graph();
  auto mng = main_graph->manager();
  if (mng == nullptr) {
    mng = Manage(main_graph, true);
    main_graph->set_manager(mng);
  }
  auto cnode = expanding_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  AnfNodePtrList inp(cnode->inputs().begin() + 1, cnode->inputs().end());
  auto out = InlineClone(expanded_graph, main_graph, inp, cnode->input(0)->scope());
  (void)mng->Replace(expanding_node, out);
#endif
#endif
}
}  // namespace mindspore::graphkernel
