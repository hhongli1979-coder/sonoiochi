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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_SIGN_SIDE_EFFECT_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_SIGN_SIDE_EFFECT_H_

#include <vector>
#include <algorithm>
#include <memory>

#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/irpass.h"
#include "ir/visitor.h"
#include "common/utils.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/ad/grad.h"

namespace mindspore {
namespace opt {
namespace irpass {
void BuildSideEffectDepends(const ParameterPtr &param, const CNodePtr &cnode);

class SignSideEffect : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override {
    if (!IsCNode(node)) {
      MS_LOG(DEBUG) << "Node: '" << node->ToString() << "' is not cnode.";
      return nullptr;
    }
    auto cnode = node->cast<CNodePtr>();
    if (!IsValueNode<Primitive>(cnode->input(0))) {
      MS_LOG(DEBUG) << "Node: '" << cnode->ToString() << "' is not primitive.";
      return nullptr;
    }
    auto side_effect_flag = IsCNodeHasEffect(cnode);
    auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    MS_LOG(ERROR) << "Primitive [" << prim->ToString() << "] effect flag: " << side_effect_flag;

    if (prim->isa<PrimitivePy>() && prim->has_signature()) {
      PrimitivePyPtr primpy = prim->cast<PrimitivePyPtr>();
      MS_LOG(ERROR) << "signature size: " << primpy->signatures().size();
      for (auto sig : primpy->signatures()) {
        MS_LOG(ERROR) << "signature name: " << sig.name;
        MS_LOG(ERROR) << "signature rw: " << sig.rw;
        MS_LOG(ERROR) << "signature kind: " << sig.kind;
        MS_LOG(ERROR) << "signature value: " << sig.default_value;
        MS_LOG(ERROR) << "signature dtype: " << sig.dtype;
        MS_LOG(ERROR) << " ";
      }
    } else {
      MS_LOG(ERROR) << "It is Primitive!";
    }

    auto &inputs = cnode->inputs();
    for (size_t i = 1; i < inputs.size(); i++) {
      if (IsParam(inputs[i])) {
        auto param = inputs[i]->cast<ParameterPtr>();
        // If Primitive has memory side effect, transfor flag to Parameters
        // If Parameter has memory side effect, set effect order at depend node
        if (side_effect_flag) {
          MS_LOG(DEBUG) << "Parameter [" << i << "] set effect flag: " << param->ToString();
          param->set_has_side_effect(true);
          BuildSideEffectDepends(param, cnode);
        } else if (param->has_side_effect() && !IsPrimitiveCNode(cnode, prim::kPrimZerosLike) &&
                   !IsPrimitiveCNode(cnode, prim::kPrimDepend) && !IsPrimitiveCNode(cnode, prim::kPrimMakeRef)) {
          MS_LOG(DEBUG) << "parameter [" << i << "] has effect flag: " << param->ToString();
          BuildSideEffectDepends(param, cnode);
        }
      }
    }
    return nullptr;
  }

  void Visit(const ValueNodePtr &node) override { x_ = node; }

 private:
  ValueNodePtr x_{nullptr};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_SIGN_SIDE_EFFECT_H_
