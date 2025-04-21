/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_MAKE_TUPLE_FROM_FPROP_ELIMINATE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_MAKE_TUPLE_FROM_FPROP_ELIMINATE_H_

#include <vector>

#include "base/base.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {MakeTuple{MakeTuple{loss0, loss1}, Partial{fg, args}}} -> {MakeTuple{loss0, loss1, Partial{fg, args}}}
class MakeTupleFromFpropEliminate : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &opt, const AnfNodePtr &node) override;

  // Find out all user of target funcgraph.
  void ModifyAllUser(const AnfNodePtr &node, const FuncGraphManagerPtr &manager, const size_t tuple_size);

  // Find out nodes that are using return value of call nodes.
  void SearchAndReplaceUser(const AnfNodePtr &use_node, const FuncGraphManagerPtr &manager, const size_t tuple_size,
                            int index);

  // Modify user
  // Node changed MakeTuple((Tensor1, Tensor2, Tensor3), partial) -> MakeTuple(Tensor1, Tensor2, Tensor3, partial)
  // Getitem(node, 0) -> MakeTuple(Getitem(node, 0), Getitem(node, 1), Getitem(node, 2))
  // Getitem(node, 1) -> Getitem(node, 3)
  void ReplaceUser(const AnfNodePtr &use_node, const FuncGraphManagerPtr &manager, const size_t tuple_size);

 private:
  std::vector<AnfNodePtr> visit_;
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_MAKE_TUPLE_FROM_FPROP_ELIMINATE_H_
