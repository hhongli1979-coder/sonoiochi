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
#include "plugin/device/ascend/optimizer/ge/maketuple_depend_remover.h"
#include <memory>
#include <vector>
#include <string>
#include "include/common/utils/anfalgo.h"
#include "mindspore/core/ops/core_ops.h"
#include "include/backend/optimizer/optimizer.h"
#include "include/backend/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
const BaseRef MakeTupleDependRemoverGe::DefinePattern() const {
  VectorRef make_tuple_node({prim::kPrimMakeTuple});
  VarPtr x1 = std::make_shared<Var>();
  return VectorRef({prim::kPrimDepend, x1, make_tuple_node});
}

const AnfNodePtr MakeTupleDependRemoverGe::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                   const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto depend_cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(depend_cnode);
  auto real_input_num = common::AnfAlgo::GetInputNum(depend_cnode);
  size_t depend_input_num = 2;
  if (real_input_num != depend_input_num) {
    MS_LOG(EXCEPTION) << "The input tensor size[" << real_input_num
                      << "] of node [" + depend_cnode->DebugString() + "] is not equal to " << depend_input_num
                      << trace::DumpSourceLines(depend_cnode);
  }
  size_t selected_input_index = 1;  // assuming 1 is the index for required input, 2 is the place-holder maketuple
  const auto selected_input = depend_cnode->input(selected_input_index);
  return selected_input;
}
}  // namespace opt
}  // namespace mindspore
