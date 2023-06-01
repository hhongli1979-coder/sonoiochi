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
#include "plugin/device/ascend/optimizer/mindir/maketuple_depend_remover.h"
#include <memory>
#include <vector>
#include <string>
#include "include/common/utils/anfalgo.h"
#include "mindspore/core/ops/core_ops.h"

namespace mindspore {
namespace opt {
std::vector<std::string> MakeTupleDependRemover::MustExistPrimitiveName() const {
  std::vector<std::string> ret;
  (void)ret.emplace_back(prim::kPrimMakeTuple->name());
  (void)ret.emplace_back(prim::kPrimDepend->name());
  return ret;
}

const BaseRef MakeTupleDependRemover::DefinePattern() const {
  VectorRef make_tuple_node({prim::kPrimMakeTuple});  // maketuple without inputs
  VarPtr x1 = std::make_shared<Var>();
  return VectorRef({prim::kPrimDepend, x1, make_tuple_node});
}

const AnfNodePtr MakeTupleDependRemover::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                 const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto depend_cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(depend_cnode);
  size_t selected_input_index = 1;  // assuming 1 is the index for required input, 2 is the place-holder maketuple
  const auto selected_input = depend_cnode->input(selected_input_index);
  return selected_input;
}
}  // namespace opt
}  // namespace mindspore
