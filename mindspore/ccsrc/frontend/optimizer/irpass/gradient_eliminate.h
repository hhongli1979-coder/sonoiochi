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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_GRADIENT_ELIMINATE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_GRADIENT_ELIMINATE_H_

#include <vector>
#include <algorithm>
#include <memory>

#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/anf_visitor.h"
#include "utils/ms_utils.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/ad/grad.h"

namespace mindspore {
namespace opt {
namespace irpass {
namespace internal {
AnfNodePtr ExpandJ(const ValueNodePtr &vnode, const pipeline::ResourceBasePtr &resource);
bool CheckIfEmbedJ(const FuncGraphPtr &func_graph);
}  // namespace internal

// {prim::kPrimJ, C}
class GetJPrim : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override {
    x_ = nullptr;
    AnfVisitor::Match(prim::kPrimJ, {IsVNode})(node);
    if (x_ != nullptr) {
      if (std::find(j_nodes_.begin(), j_nodes_.end(), node) == j_nodes_.end()) {
        j_nodes_.push_back(node->cast<CNodePtr>());
      }
    }
    return nullptr;
  }

  void Visit(const ValueNodePtr &node) override { x_ = node; }
  static std::vector<CNodePtr> j_nodes_;

 private:
  ValueNodePtr x_{nullptr};
};

class ExpandJPrim : public AnfVisitor {
 public:
  ExpandJPrim() = default;
  virtual ~ExpandJPrim() = default;
  bool operator()(const FuncGraphPtr &func_graph, const OptimizerPtr &optimizer) {
    std::vector<CNodePtr> todo;
    for (auto &j_node : GetJPrim::j_nodes_) {
      if (!internal::CheckIfEmbedJ(GetValueNode<FuncGraphPtr>(j_node->input(1)))) {
        todo.push_back(j_node);
      }
    }
    bool change = false;
    for (auto &j : todo) {
      auto expanded_j = internal::ExpandJ(j->input(1)->cast<ValueNodePtr>(), optimizer->resource());
      auto manager = optimizer->resource()->manager();
      manager->Replace(j, expanded_j);
      change = true;
    }
    GetJPrim::j_nodes_.clear();
    return change;
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_GRADIENT_ELIMINATE_H_
