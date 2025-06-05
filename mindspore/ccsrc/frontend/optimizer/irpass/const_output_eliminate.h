/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_CONST_OUTPUT_ELIMINATE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_CONST_OUTPUT_ELIMINATE_H_

#include <vector>

#include "base/base.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"
#include "utils/ordered_map.h"

namespace mindspore::opt::irpass {
// {a=makeTule(0, 0, 0);return a;} --> {a=makeTuple(0,0,0); b=depend(0, a); return b;}
// {a=makeTule(0, 0, 0, grad);return a;} --> {a=makeTuple(0,0,0); c=makeTuple(0, grad); b=depend(c, a); return b;}
class ConstOutputEliminater : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;

 private:
  bool grad_mode_ = false;
  size_t grad_index_ = 0;
  AbstractBasePtr new_out_abstract_ = nullptr;
  OrderedMap<TypeId, AnfNodePtr> type_node_pair_;

  void Reset();

  AbstractBasePtr GetTupleAbstract(const std::vector<AnfNodePtr> &inputs) const;
  bool IsTupleAllZero(const AnfNodePtr &node);
  bool IsEliminate(const AnfNodePtr &node);
  bool DoProcess(const FuncGraphPtr &func, bool is_replace = false);
  bool SubUsersProcess(const AnfNodeIndexSet &users, bool is_replace);
  bool ConstNodeRealUserProcess(const AnfNodePtr &node, const FuncGraphPtr &func, bool is_replace);
  tensor::TensorPtr Tensor0Builder(TypePtr element_type = nullptr) const;
  bool RealUserCallerCheck(const AnfNodePtr &node, const FuncGraphPtr &func);
};
}  // namespace mindspore::opt::irpass

#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_CONST_OUTPUT_ELIMINATE_H_
