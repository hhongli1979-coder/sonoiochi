/**
 * Copyright 2022-2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_REMOTE_OPS_DEPEND_ELIMINATE_H
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_REMOTE_OPS_DEPEND_ELIMINATE_H

#include <algorithm>
#include <memory>
#include <vector>
#include <string>

#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "include/common/utils/utils.h"
#include "pipeline/jit/ps/remote_memory.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_d.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"

namespace mindspore {
namespace opt {
namespace irpass {
class RemoteOpsDependEliminator : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    if (!remote_memory::IsRemoteOpsCNode(node)) {
      return nullptr;
    }
    // todo: GradLoad handle later.
    if (IsPrimitiveCNode(node, prim::kPrimGradLoad)) {
      return nullptr;
    }
    auto cnode = node->cast_ptr<CNode>();
    auto prim_node = cnode->input(kIndex0);
    auto data_node = cnode->input(kIndex1);
    if (!IsPrimitiveCNode(data_node, prim::kPrimDepend)) {
      return nullptr;
    }
    auto depend_node = cnode->input(kIndex2);
    auto sync_node = cnode->input(kIndex3);
    AnfNodePtrList new_depend_inputs{NewValueNode(prim::kPrimMakeTuple)};
    if (IsPrimitiveCNode(depend_node, prim::kPrimMakeTuple)) {
      auto depend_cnode = depend_node->cast_ptr<CNode>();
      const auto &depend_cnode_inputs = depend_cnode->inputs();
      for (size_t i = 1; i < depend_cnode_inputs.size(); ++i) {
        (void)new_depend_inputs.emplace_back(depend_cnode_inputs[i]);
      }
    } else if (depend_node->isa<CNode>()) {
      (void)new_depend_inputs.emplace_back(depend_node);
    }
    auto real_data_node = data_node;
    while (IsPrimitiveCNode(real_data_node, prim::kPrimDepend)) {
      auto real_data_cnode = real_data_node->cast_ptr<CNode>();
      // todo: 如果依赖边是MakeTuple节点，需要进一步拆开添加。
      real_data_node = real_data_cnode->input(kIndex1);
      (void)new_depend_inputs.emplace_back(real_data_cnode->input(kIndex2));
    }
    auto fg = cnode->func_graph();
    MS_EXCEPTION_IF_NULL(fg);
    auto new_depend_node = fg->NewCNode(new_depend_inputs);
    return fg->NewCNode({prim_node, real_data_node, new_depend_node, sync_node});
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_REMOTE_OPS_DEPEND_ELIMINATE_H

