/**
 * Copyright 2021-2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_PARAMETER_ELIMINATE_H
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_PARAMETER_ELIMINATE_H

#include <vector>

#include "base/base.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"

namespace mindspore {
namespace opt {
namespace irpass {
class ParameterEliminator {
 public:
  ParameterEliminator() = default;
  virtual ~ParameterEliminator() = default;
  bool operator()(const FuncGraphPtr &func_graph, const OptimizerPtr &);
  void set_eliminate_only_returned_parameter(bool eliminate_only_returned_parameter);

 private:
  bool eliminate_only_returned_parameter_{false};
};

class PartialUnusedArgsEliminate {
 public:
  PartialUnusedArgsEliminate() = default;
  virtual ~PartialUnusedArgsEliminate() = default;
  bool operator()(const FuncGraphPtr &func_graph);

 private:
  static bool HasAbstractFunction(const AnfNodePtr &node);
  static bool GetUserPartialNodes(const FuncGraphPtr &fg, std::vector<CNodePtr> *partial_nodes);
  static bool GetPartialRepl(const std::vector<CNodePtr> &partial_nodes,
                             const std::vector<size_t> &unused_parameter_idx,
                             mindspore::HashMap<AnfNodePtr, AnfNodePtr> *repl);
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_PARAMETER_ELIMINATE_H
