/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "pipeline/jit/static_analysis/updatestate_add_depend.h"
#include <algorithm>
#include <map>
#include <queue>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <utility>
#include "base/core_ops.h"

namespace mindspore::pipeline {
namespace {

class AddDepend {
 public:
  explicit AddDepend(const FuncGraphPtr &func_graph) : func_graph_(func_graph), manager_(func_graph->manager()) {
    MS_EXCEPTION_IF_NULL(func_graph_);
    MS_EXCEPTION_IF_NULL(manager_);
  }
  ~AddDepend() = default;

  void Run() {
    auto nodes = TopoSort(func_graph_->get_return());
    for (auto &node : nodes) {
      if (!IsPrimitiveCNode(node, prim::kPrimUpdateState)) {
        // Skip nodes other than UpdateState.
        continue;
      }
      auto update_state = node->cast<CNodePtr>();
      UpdateStateConvertDepend(update_state);
    }
  }

 private:
  AnfNodePtr InputConvertDepend(const AnfNodePtr &node) {
    MS_EXCEPTION_IF_NULL(node);
    auto depend_op = NewValueNode(prim::kPrimDepend);
    auto value = MakeValue<bool>(true);
    MS_EXCEPTION_IF_NULL(value);
    auto value_node = NewValueNode(value);
    auto depend = func_graph_->NewCNode({depend_op, value_node, node});
    MS_EXCEPTION_IF_NULL(value->ToAbstract());
    depend->set_abstract(value->ToAbstract());
    depend->set_scope(node->scope());
    return depend;
  }

  // handle UpdateState(u, node1, node2, ...) to:
  // depend1 = depend(true, node1)
  // depend2 = depend(true, node2)
  // ...
  // UpdateState(u, depend1, depend2)
  void UpdateStateConvertDepend(const CNodePtr &update_state) {
    MS_EXCEPTION_IF_NULL(update_state);
    constexpr size_t kInputIndex = 2;
    std::vector<AnfNodePtr> update_state_inputs{NewValueNode(prim::kPrimUpdateState), update_state->input(1)};
    for (size_t index = kInputIndex; index < update_state->inputs().size(); index++) {
      auto input = update_state->input(index);
      MS_EXCEPTION_IF_NULL(input);
      if (IsPrimitiveCNode(input, prim::kPrimMakeTuple)) {
        auto make_tuple = input->cast<CNodePtr>();
        MS_EXCEPTION_IF_NULL(make_tuple);
        std::vector<AnfNodePtr> make_tuple_inputs{NewValueNode(prim::kPrimMakeTuple)};
        for (size_t tuple_index = 1; tuple_index < make_tuple->inputs().size(); tuple_index++) {
          auto node = make_tuple->input(tuple_index);
          MS_EXCEPTION_IF_NULL(node);
          auto input_depend = InputConvertDepend(node);
          MS_EXCEPTION_IF_NULL(input_depend);
          make_tuple_inputs.emplace_back(input_depend);
        }
        auto new_make_tuple = func_graph_->NewCNode(make_tuple_inputs);
        // Set abstract for the MakeTuple node.
        abstract::AbstractBasePtrList element_abstracts;
        std::transform(make_tuple_inputs.begin() + 1, make_tuple_inputs.end(), std::back_inserter(element_abstracts),
                       [](const AnfNodePtr &in) {
                         MS_EXCEPTION_IF_NULL(in);
                         return in->abstract();
                       });
        new_make_tuple->set_abstract(std::make_shared<abstract::AbstractTuple>(element_abstracts));
        new_make_tuple->set_scope(make_tuple->scope());
        update_state_inputs.emplace_back(new_make_tuple);
      } else {
        auto depend = InputConvertDepend(input);
        MS_EXCEPTION_IF_NULL(depend);
        update_state_inputs.emplace_back(depend);
      }
    }
    auto new_update_state = func_graph_->NewCNode(update_state_inputs);
    new_update_state->set_abstract(update_state->abstract());
    new_update_state->set_scope(update_state->scope());
    manager_->Replace(update_state, new_update_state);
  }

  const FuncGraphPtr &func_graph_;
  FuncGraphManagerPtr manager_;
};
}  // namespace

// updatestate inputs convert depends
// To reduce the data transmission overhead of the cut graph during VM.
void UpdateStateAddDepend(const FuncGraphPtr &func_graph) {
  if (!func_graph->ContainMultiTarget()) {
    return;
  }
  AddDepend add_depend(func_graph);
  add_depend.Run();
}
}  // namespace mindspore::pipeline
