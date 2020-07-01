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

#ifndef MINDSPORE_CCSRC_OPTIMIZER_IRPASS_PRIM_EVAL_VALUE_H_
#define MINDSPORE_CCSRC_OPTIMIZER_IRPASS_PRIM_EVAL_VALUE_H_

#include "ir/anf.h"
#include "optimizer/optimizer.h"
#include "optimizer/irpass.h"
#include "ir/visitor.h"
#include "pipeline/static_analysis/prim.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim, Xs} which Xs are ValueNode
class PrimEvalValue : public AnfVisitor {
 public:
  PrimEvalValue() {}
  ~PrimEvalValue() override = default;

  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    auto cnode = node->cast<CNodePtr>();
    auto &inputs = cnode->inputs();
    if (inputs.size() < 1) {
      return nullptr;
    }
    const auto &prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    MS_EXCEPTION_IF_NULL(prim);
    if (!abstract::CanEvalValue(prim)) {
      return nullptr;
    }
    bool all_is_value_node = std::all_of(inputs.cbegin() + 1, inputs.cend(), [](const AnfNodePtr &inp) {
      return IsValueNode<Scalar>(inp) || IsValueNode<tensor::Tensor>(inp);
    });

    if (!all_is_value_node) {
      return nullptr;
    }

    auto fg = node->func_graph();
    inputs[0]->set_abstract(nullptr);

    return fg->NewCNode(inputs);
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_OPTIMIZER_IRPASS_PRIM_EVAL_VALUE_H_
