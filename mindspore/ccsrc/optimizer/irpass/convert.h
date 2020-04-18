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

#ifndef MINDSPORE_CCSRC_OPTIMIZER_IRPASS_CONVERT_H_
#define MINDSPORE_CCSRC_OPTIMIZER_IRPASS_CONVERT_H_

#include <vector>

#include "optimizer/optimizer.h"
#include "optimizer/irpass.h"
#include "ir/visitor.h"
#include "ir/func_graph.h"
#include "operator/ops.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim::kPrimPrint, Xs} -> {prim::kPrimPrint, {prim::kPrinMakeTuple, Xs}}
class PrintTupleWrapper : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    if (!IsPrimitiveCNode(node, prim::kPrimPrint)) {
      return nullptr;
    }

    // already be {prim::kPrimPrint, {prim::kPrinMakeTuple, Xs}}
    auto cnode = node->cast<CNodePtr>();
    if (cnode->size() == 2 && IsPrimitiveCNode(cnode->input(1), prim::kPrimMakeTuple)) {
      return nullptr;
    }

    std::vector<AnfNodePtr> args;
    args.push_back(NewValueNode(prim::kPrimMakeTuple));

    // {prim::kPrimPrint, Xs}
    auto &inputs = cnode->inputs();
    (void)args.insert(args.end(), inputs.begin() + 1, inputs.end());

    // {prim::kPrinMakeTuple, Xs}
    auto fg = node->func_graph();
    auto tuple = NewCNode(args, fg);
    auto print = GetValueNode<PrimitivePtr>(cnode->input(0));
    return NewCNode({NewValueNode(print), tuple}, fg);
  }
};

// {Mul, {depend, Y, {Assign, Z1, Z2}}, Xs} ->
// {depend, {Mul, Y, Xs}, {ControlDepend, {Mul, Y, Xs}, {Assign, Z1, Z2}}}}
class ControlDependReorder : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    if (!IsPrimitiveCNode(node, prim::kPrimMul)) {
      return nullptr;
    }

    auto cnode = node->cast<CNodePtr>();
    size_t size = cnode->size();
    size_t index = 0;
    for (size_t i = 1; i < size; i++) {
      if (IsPrimitiveCNode(cnode->input(i), prim::kPrimDepend)) {
        index = i;
        break;
      }
    }

    if (index == 0) {
      return nullptr;
    }

    auto depend = cnode->input(index)->cast<CNodePtr>();
    AnfVisitor::Match(prim::kPrimDepend, {IsNode, IsCNode})(depend);
    if (assign_ == nullptr) {
      return nullptr;
    }

    // replace depend to y
    cnode->set_input(index, y_);

    // create controldepend
    auto control_depend = NewCNode({NewValueNode(prim::kPrimControlDepend), node, assign_}, node->func_graph());

    // set depend
    depend->set_input(1, node);
    depend->set_input(2, control_depend);

    return depend;
  }

  void Visit(const AnfNodePtr &node) override {
    if (IsPrimitiveCNode(node, prim::kPrimAssign) && y_ != nullptr) {
      assign_ = node;
    } else {
      y_ = node;
    }
  }

  void Reset() {
    y_ = nullptr;
    assign_ = nullptr;
  }

 private:
  AnfNodePtr assign_{nullptr}, y_{nullptr};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // #ifndef MINDSPORE_CCSRC_OPTIMIZER_IRPASS_CONVERT_H_
