/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_STACK_UNSTACK_ELIMINATE_H
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_STACK_UNSTACK_ELIMINATE_H

#include <algorithm>
#include <memory>
#include <optional>
#include <vector>
#include <string>

#include "frontend/optimizer/optimizer_caller.h"
#include "mindspore/core/ops/op_utils.h"
#include "mindspore/core/ops/array_ops.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim::kPrimStack, {prim::kPrimUnstack, X}} => X
// prim::kPrimUnstack and prim::kPrimStack should have same attribute value of kAttrNum and kAttrAxis.
class StackUnstackEliminator : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();

    if (!IsPrimitiveCNode(node, prim::kPrimUnstack)) {
      return nullptr;
    }

    if (!FetchUnstackAttrs(node)) {
      return nullptr;
    }
    AnfVisitor::Match(prim::kPrimUnstack, {IsCNode})(node);

    if (is_match_) {
      return stack_->input(1);
    }
    return nullptr;
  }

  void Visit(const CNodePtr &cnode) override {
    if (IsPrimitiveCNode(cnode, prim::kPrimStack)) {
      if (cnode->size() != kSizeThree) {
        MS_EXCEPTION(ValueError) << "Stack should have three inputs, but got " << cnode->size();
      }

      auto tuple_x = cnode->input(kIndex1);
      if (!IsAbstractReady(tuple_x)) {
        return;
      }
      auto tuple_x_shape = GetBaseShape(tuple_x);
      if (tuple_x_shape->isa<abstract::DynamicSequenceShape>()) {
        return;
      }
      auto tuple_shape = tuple_x_shape->cast<abstract::TupleShapePtr>();
      MS_EXCEPTION_IF_NULL(tuple_shape);
      auto num = tuple_shape->size();

      auto axis_node = cnode->input(kIndex2);
      auto axis_res = GetAxisValue(axis_node);
      if (!axis_res.has_value()) {
        return;
      }
      auto axis = axis_res.value();
      if (num == num_ && axis == axis_) {
        is_match_ = true;
        stack_ = cnode;
      }
    }
  }

  bool FetchUnstackAttrs(const AnfNodePtr &node) {
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);

    auto axis_node = cnode->input(kIndex2);
    auto axis_res = GetAxisValue(axis_node);
    if (!axis_res.has_value()) {
      return false;
    }

    auto x = cnode->input(kIndex1);
    if (!IsAbstractReady(x)) {
      return false;
    }
    auto x_base_shape = GetBaseShape(x);
    auto x_shape = x_base_shape->GetShapeVector();
    if (IsDynamicRank(x_shape)) {
      return false;
    }
    num_ = x_shape.size();
    axis_ = axis_res.value();
    return true;
  }

  void Reset() {
    is_match_ = false;
    num_ = 0;
    axis_ = 0;
    stack_ = nullptr;
  }

 private:
  bool IsAbstractReady(const AnfNodePtr &node) const {
    MS_EXCEPTION_IF_NULL(node);
    auto node_abs = node->abstract();
    return node_abs != nullptr;
  }

  BaseShapePtr GetBaseShape(const AnfNodePtr &x) const {
    MS_EXCEPTION_IF_NULL(x);
    auto abs = x->abstract();
    MS_EXCEPTION_IF_NULL(abs);
    auto base_shape = abs->GetShape();
    MS_EXCEPTION_IF_NULL(base_shape);
    return base_shape;
  }

  std::optional<int64_t> GetAxisValue(const AnfNodePtr &axis_node) const {
    MS_EXCEPTION_IF_NULL(axis_node);
    if (!IsAbstractReady(axis_node)) {
      return std::nullopt;
    }
    auto axis_abs = axis_node->abstract();
    auto axis_value = axis_abs->GetValue();
    return ops::GetScalarValue<int64_t>(axis_value);
  }

  bool is_match_{false};
  size_t num_{0};
  int64_t axis_{0};
  CNodePtr stack_{nullptr};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_STACK_UNSTACK_ELIMINATE_H
