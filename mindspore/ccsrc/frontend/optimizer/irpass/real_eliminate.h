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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_REAL_ELIMINATE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_REAL_ELIMINATE_H_

#include "frontend/optimizer/anf_visitor.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim::kPrimReal, X}
class RealEliminater : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    src_ = nullptr;
    AnfVisitor::Match(prim::kPrimReal, {IsNode})(node);
    // src type check
    auto src_type = src_->Type();
    if (src_type == nullptr || !src_type->isa<TensorType>()) {
      return nullptr;
    }

    src_type = src_type->cast<TensorTypePtr>()->element();
    MS_EXCEPTION_IF_NULL(src_type);

    if (src_type->type_id() != kNumberTypeComplex64 && src_type->type_id() != kNumberTypeComplex128) {
      // If 2nd input of real is a depend, can't erase cast directly, but should replace cast with a new depend.
      if (IsPrimitiveCNode(node->cast<CNodePtr>()->input(1), prim::kPrimDepend)) {
        auto new_depend =
          node->func_graph()->NewCNode({NewValueNode(prim::kPrimDepend), src_, node->cast<CNodePtr>()->input(1)});
        return new_depend;
      }
      return src_;
    }

    return nullptr;
  }
  void Visit(const AnfNodePtr &node) override {
    if (src_ == nullptr) {
      src_ = node;
    }
  }

 private:
  AnfNodePtr src_{nullptr};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_REAL_ELIMINATE_H_
