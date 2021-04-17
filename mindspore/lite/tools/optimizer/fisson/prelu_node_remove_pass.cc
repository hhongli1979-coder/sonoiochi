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
#include "tools/optimizer/fisson/prelu_node_remove_pass.h"
#include <vector>
#include "tools/optimizer/common/gllo_utils.h"
#include "mindspore/lite/include/errorcode.h"

namespace mindspore::opt {
bool RemovePreluOpPass::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);

  auto manager = func_graph->manager();
  MS_ASSERT(manager != nullptr);

  std::vector<AnfNodePtr> node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    for (size_t i = 1; i < cnode->size(); i++) {
      const AnfNodePtr &in_node = cnode->input(i);
      if (!utils::isa<CNodePtr>(in_node)) {
        continue;
      }
      auto in_cnode = in_node->cast<CNodePtr>();
      if (CheckPrimitiveType(in_cnode, prim::kPrimPRelu) || CheckPrimitiveType(in_cnode, prim::kPrimActivation)) {
        (void)manager->Replace(cnode->input(i), in_cnode->input(1));
      }
    }
  }
  return true;
}
}  // namespace mindspore::opt
