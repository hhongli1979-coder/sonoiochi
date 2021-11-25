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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_RESIZE_BILINEAR_CAST_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_RESIZE_BILINEAR_CAST_H_

#include <vector>
#include <memory>
#include <algorithm>

#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"

namespace mindspore {
namespace opt {
namespace irpass {
// Temporary patch for the output dtype mismatch, ResizeBilinear on Ascend always return Float32 tensor.
// If the input type of ResizeBilinear is Float16, manually insert the cast.
// {kPrimResizeBilinear, x} -> {kPrimCast, {kPrimResizeBilinear, x}, Float16}
class ResizeBilinearCast : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimResizeBilinear, {IsNode})(node);

    // Check if the pattern matches.
    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    // Avoid recursively inserting cast.
    if (IsUsedByCast(node)) {
      return nullptr;
    }

    // Get cast prim.
    const char kOpsFunctionModelName[] = "mindspore.ops.functional";
    static py::object cast_prim = parse::python_adapter::GetPyFn(kOpsFunctionModelName, "cast");
    const auto &adapter = py::cast<PrimitivePyAdapterPtr>(cast_prim);
    MS_EXCEPTION_IF_NULL(adapter);
    auto prim = adapter->attached_primitive();
    if (prim == nullptr) {
      prim = std::make_shared<PrimitivePy>(cast_prim, adapter);
    }

    // Insert cast.
    auto type_node = NewValueNode(type_);
    type_node->set_abstract(type_->ToAbstract());
    auto new_node = node->func_graph()->NewCNode({NewValueNode(prim), node, type_node});
    new_node->set_abstract(node->abstract());
    return new_node;
  }

  void Visit(const AnfNodePtr &node) override {
    auto type_ptr = node->Type();
    if (type_ptr == nullptr || !type_ptr->isa<TensorType>()) {
      return;
    }
    TypePtr type = type_ptr->cast<TensorTypePtr>()->element();
    MS_EXCEPTION_IF_NULL(type);
    if (type->type_id() == kNumberTypeFloat16) {
      is_match_ = true;
      type_ = type;
    }
  }

  void Reset() {
    is_match_ = false;
    type_ = nullptr;
  }

  bool IsUsedByCast(const AnfNodePtr &node) {
    FuncGraphPtr func_graph = node->func_graph();
    MS_EXCEPTION_IF_NULL(func_graph);
    FuncGraphManagerPtr manager = func_graph->manager();
    MS_EXCEPTION_IF_NULL(manager);
    auto &node_users = manager->node_users();
    auto iter = node_users.find(node);
    if (iter == node_users.end()) {
      return false;
    }

    const auto &node_set = iter->second;
    for (const auto &node_index : node_set) {
      if (IsPrimitiveCNode(node_index.first, prim::kPrimCast)) {
        return true;
      }
    }
    return false;
  }

 private:
  bool is_match_{false};
  TypePtr type_{nullptr};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_RESIZE_BILINEAR_CAST_H_
