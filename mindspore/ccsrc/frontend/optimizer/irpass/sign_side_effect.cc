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

#include "frontend/optimizer/irpass/sign_side_effect.h"
#include <utility>
#include "frontend/operator/ops.h"

namespace mindspore {
namespace opt {
namespace irpass {
std::vector<AnfNodePtr> AddSideEffectDepends(const FuncGraphPtr &root, const ParameterPtr &param, const CNodePtr &cnode,
                                             const CNodePtr &ret) {
  std::vector<AnfNodePtr> new_inputs{NewValueNode(prim::kPrimDepend)};
  bool find_parameter = false;
  auto &inputs = ret->inputs();
  for (size_t i = 1; i < inputs.size(); i++) {
    if (IsPrimitiveCNode(inputs[i], prim::kPrimMakeTuple)) {
      auto cur_cnode = inputs[i]->cast<CNodePtr>();
      if (cur_cnode->size() >= 2 && IsParam(cur_cnode->input(1))) {
        auto cur_param = cur_cnode->input(1)->cast<ParameterPtr>();
        if (cur_param == param) {
          MS_LOG(DEBUG) << "Parameter " << param->ToString() << " match " << cur_param->ToString();
          auto make_tuple_inputs = cur_cnode->inputs();
          make_tuple_inputs.emplace_back(cnode);
          new_inputs.push_back(root->NewCNode(make_tuple_inputs));
          find_parameter = true;
          continue;
        }
      }
    }
    new_inputs.push_back(inputs[i]);
  }
  if (!find_parameter) {
    std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple), param, cnode};
    new_inputs.push_back(root->NewCNode(make_tuple_inputs));
  }
  return new_inputs;
}

void BuildSideEffectDepends(const ParameterPtr &param, const CNodePtr &cnode) {
  auto func_graph = cnode->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);

  // Get root func_graph and return node
  auto roots = mng->roots();
  if (roots.size() != 1) {
    MS_LOG(EXCEPTION) << "Roots size[" << roots.size() << "] is not equal to 1.";
  }
  auto root_fg = roots.back();
  auto old_ret = root_fg->output();

  // Get inputs and build new return node
  std::vector<AnfNodePtr> new_inputs;
  if (IsPrimitiveCNode(old_ret, prim::kPrimDepend)) {
    new_inputs = AddSideEffectDepends(root_fg, param, cnode, old_ret->cast<CNodePtr>());
    MS_LOG(DEBUG) << "Already has depend node in current funcgraph.";
  } else {
    std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple), param, cnode};
    auto make_tuple = root_fg->NewCNode(make_tuple_inputs);
    new_inputs = {NewValueNode(prim::kPrimDepend), old_ret, make_tuple};
    MS_LOG(DEBUG) << "Add depend node in current funcgraph.";
  }
  auto new_ret = NewCNode(new_inputs, root_fg);
  (void)mng->Replace(old_ret, new_ret);
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
