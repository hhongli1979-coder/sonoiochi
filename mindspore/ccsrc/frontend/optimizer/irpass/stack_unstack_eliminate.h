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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_STACK_UNSTACK_ELIMINATE_H
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_STACK_UNSTACK_ELIMINATE_H

#include "base/base.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim::kPrimStack, {prim::kPrimUnstack, X}} => X
// prim::kPrimUnstack and prim::kPrimStack should have same attribute value of kAttrNum and kAttrAxis.
class StackUnstackEliminator : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const CNodePtr &cnode) override;
  bool FetchUnstackAttrs(const AnfNodePtr &node);
  void Reset();

 private:
  bool is_match_{false};
  int64_t num_{0};
  int64_t axis_{0};
  CNodePtr stack_{nullptr};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_STACK_UNSTACK_ELIMINATE_H
