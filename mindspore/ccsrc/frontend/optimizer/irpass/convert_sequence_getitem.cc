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

#include <vector>
#include <memory>
#include <algorithm>

#include "abstract/abstract_value.h"
#include "pipeline/jit/ps/action.h"
#include "pipeline/jit/ps/parse/parse.h"
#include "pipeline/jit/ps/parse/parse_base.h"
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/arithmetic_ops.h"
#include "frontend/optimizer/irpass/convert_sequence_getitem.h"

namespace mindspore {
namespace opt {
namespace irpass {
bool ConvertSequenceGetItemBoolIndex(const FuncGraphPtr &graph, const FuncGraphManagerPtr &manager) {
  MS_EXCEPTION_IF_NULL(graph);
  AnfNodePtr return_node = graph->get_return();
  MS_EXCEPTION_IF_NULL(return_node);
  std::vector<AnfNodePtr> all_nodes = TopoSort(return_node);
  CNodePtr former_node = nullptr;
  CNodePtr latter_node = nullptr;
  bool change = false;
  for (auto &node : all_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    if (!IsPrimitiveCNode(node, prim::kPrimTupleGetItem) && !IsPrimitiveCNode(node, prim::kPrimListGetItem)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    constexpr size_t input_size = 3;
    if (cnode->size() < input_size) {
      continue;
    }
    constexpr size_t target_index = 2;
    auto target_node = cnode->input(target_index);
    MS_EXCEPTION_IF_NULL(target_node);
    auto target_abs = target_node->abstract();
    if (target_abs == nullptr) {
      continue;
    }
    auto target_abs_val = target_abs->BuildValue();
    MS_EXCEPTION_IF_NULL(target_abs_val);
    if (target_abs_val != kValueAny) {
      continue;
    }
    auto target_abs_type = target_abs->BuildType();
    MS_EXCEPTION_IF_NULL(target_abs_type);
    if (!target_abs_type->isa<Bool>()) {
      continue;
    }
    FuncGraphPtr true_fg = nullptr;
    {
      TraceGuard guard(std::make_shared<TraceCopy>(node->debug_info()));
      true_fg = std::make_shared<FuncGraph>();
      true_fg->set_output(NewValueNode(MakeValue<int64_t>(1)));
    }
    FuncGraphPtr false_fg = nullptr;
    {
      TraceGuard guard(std::make_shared<TraceCopy>(node->debug_info()));
      false_fg = std::make_shared<FuncGraph>();
      false_fg->set_output(NewValueNode(MakeValue<int64_t>(0)));
    }
    auto scalar_cast_func_node =
      graph->NewCNode({NewValueNode(prim::kPrimSwitch), target_node, NewValueNode(true_fg), NewValueNode(false_fg)});
    auto scalar_cast_node = graph->NewCNode({scalar_cast_func_node});
    // Make former node as latter node's input.
    auto tr = manager->Transact();
    tr.SetEdge(node, target_index, scalar_cast_node);
    tr.Commit();
    change = true;
  }
  return change;
}

bool ConvertSequenceGetItem(const FuncGraphPtr &root, const pipeline::ResourcePtr &resource) {
  auto manager = resource->manager();
  const auto func_graphs_used_total = root->func_graphs_used_total();
  bool change = false;
  for (const auto &fg : func_graphs_used_total) {
    auto cur_change = ConvertSequenceGetItemBoolIndex(fg, manager);
    change = change || cur_change;
  }
  bool root_change = ConvertSequenceGetItemBoolIndex(root, manager);
  change = change || root_change;
  if (change) {
    abstract::AbstractBasePtrList new_args_spec;
    (void)std::transform(root->parameters().begin(), root->parameters().end(), std::back_inserter(new_args_spec),
                         [](const AnfNodePtr &param) -> AbstractBasePtr { return param->abstract(); });
    (void)pipeline::Renormalize(resource, root, new_args_spec);
  }
  return change;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
