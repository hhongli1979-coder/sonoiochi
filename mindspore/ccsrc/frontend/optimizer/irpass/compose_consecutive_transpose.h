/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_COMPOSE_CONSECUTIVE_TRANSPOSE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_COMPOSE_CONSECUTIVE_TRANSPOSE_H_

#include <vector>
#include <algorithm>

#include "frontend/optimizer/irpass.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/operator/ops.h"

namespace mindspore {
namespace opt {
namespace irpass {
// check if node is value tuple and ascends one by one from zero. e.g., (0, 1, 2, 3)
// {PrimTranspose, X, AscendingNums}
class ComposeConsecutiveTranspose : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    MS_LOG(DEBUG) << "enter ComposeConsecutiveTranspose.";
    is_match_ = false;

    auto fg = node->func_graph();
    MS_EXCEPTION_IF_NULL(fg);

    auto IsTransposeCNode = [](const AnfNodePtr &node) -> bool { return IsPrimitiveCNode(node, prim::kPrimTranspose); };
    AnfVisitor::Match(prim::kPrimTranspose, {IsTransposeCNode, IsVNode})(node);
    if (!is_match_) {
      MS_LOG(INFO) << "ComposeConsecutiveTranspose mismatch. " << node->DebugString();
      return nullptr;
    }

    auto curr_cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(curr_cnode);

    auto prev_cnode = curr_cnode->input(1)->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(prev_cnode);

    if (IsMultiUser(fg, prev_cnode)) {
      MS_LOG(INFO) << "ComposeConsecutiveTranspose mismatch. " << prev_cnode->DebugString();
      return nullptr;
    }

    auto curr_perm_node = curr_cnode->input(2)->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(curr_perm_node);
    auto curr_perm = GetValue<std::vector<int64_t>>(curr_perm_node->value());

    auto prev_perm_node = prev_cnode->input(2)->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(prev_perm_node);
    auto prev_perm = GetValue<std::vector<int64_t>>(prev_perm_node->value());

    std::vector<int64_t> perm = ComposeTransposes(prev_perm, curr_perm);

    auto input = prev_cnode->input(1);
    auto transpose_new = fg->NewCNode({NewValueNode(prim::kPrimTranspose), input, NewValueNode(MakeValue(perm))});
    transpose_new->set_scope(prev_cnode->scope());

    MS_LOG(DEBUG) << "ComposeConsecutiveTranspose success.";
    return transpose_new;
  }

  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

 private:
  std::vector<int64_t> ComposeTransposes(const std::vector<int64_t> &t1, const std::vector<int64_t> &t2) {
    MS_ASSERT(t1.size() == t2.size());
    std::vector<int64_t> ret;
    ret.reserve(t1.size());
    for (const auto &i : t2) {
      ret.push_back(t1.at(i));
    }
    return ret;
  }

  bool IsMultiUser(const FuncGraphPtr &fg, const AnfNodePtr &node) {
    MS_EXCEPTION_IF_NULL(fg);
    MS_EXCEPTION_IF_NULL(node);

    auto mng = fg->manager();
    MS_EXCEPTION_IF_NULL(mng);
    auto iter = mng->node_users().find(node);
    if (iter == mng->node_users().end()) {
      MS_LOG(DEBUG) << "node has no output in manager";
      return false;
    }
    if (iter->second.size() != 1) {
      MS_LOG(DEBUG) << "fusion node has multi output nodes";
      return true;
    }
    return false;
  }

  bool is_match_{false};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_COMPOSE_CONSECUTIVE_TRANSPOSE_H_
