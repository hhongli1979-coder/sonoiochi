/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/ge/insert_tensormove_for_axis0_concat.h"
#include <map>
#include <vector>
#include <utility>
#include "ops/array_ops.h"
#include "ops/sequence_ops.h"
#include "ops/framework_ops.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
void InsertTensorMoveForConcat(const CNodePtr &concat_input_cnode, const FuncGraphManagerPtr &manager,
                               const FuncGraphPtr &graph) {
  for (size_t i = 1; i < concat_input_cnode->size(); ++i) {
    auto input_param = concat_input_cnode->input(i);
    std::vector<AnfNodePtr> tensor_move_input{NewValueNode(prim::kPrimTensorMove), input_param};
    auto tensor_move = graph->NewCNode(tensor_move_input);
    tensor_move->set_abstract(input_param->abstract()->Clone());
    manager->Replace(input_param, tensor_move);
  }
}
}  // namespace

bool InsertTensorMoveForAxis0Concat::Run(const FuncGraphPtr &graph) {
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  const auto &node_list = TopoSort(graph->get_return());
  bool changed = false;
  for (auto &node : node_list) {
    MS_EXCEPTION_IF_NULL(node);
    if (!IsPrimitiveCNode(node, prim::kPrimConcat)) {
      continue;
    }
    auto concat_cnode = node->cast<CNodePtr>();
    auto concat_prim = GetCNodePrimitive(concat_cnode);
    auto axis = GetValue<int64_t>(concat_prim->GetAttr(kAttrAxis));
    if (axis != 0) {
      continue;
    }
    auto concat_input = concat_cnode->input(kIndex1);
    if (!IsPrimitiveCNode(concat_input, prim::kPrimMakeTuple)) {
      continue;
    }
    auto make_tuple_cnode = concat_input->cast<CNodePtr>();
    bool all_input_param = true;
    for (size_t i = 1; i < make_tuple_cnode->size(); ++i) {
      if (!make_tuple_cnode->input(i)->isa<Parameter>()) {
        all_input_param = false;
        break;
      }
    }
    if (!all_input_param) {
      continue;
    }
    InsertTensorMoveForConcat(make_tuple_cnode, manager, graph);
    changed = true;
  }
  return changed;
}
}  // namespace opt
}  // namespace mindspore
