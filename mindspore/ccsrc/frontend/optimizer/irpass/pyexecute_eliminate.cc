/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.2 (the "License");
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

#include "frontend/optimizer/irpass/pyexecute_eliminate.h"

#include <memory>
#include <vector>

#include "mindspore/core/ops/framework_ops.h"
#include "frontend/operator/ops.h"

namespace mindspore::opt::irpass {
// Covert:
// subfunc(arg1, arg2, ..., io1) {
// pyexecute1 = PyExecute(script1, key1, value1, io1)
// pyexecute2 = PyExecute(script2, key2, value2, io2, pyexecute1)
// ...
// }
// To:
// subfunc(arg1, arg2, ..., ) {
// pyexecute1 = PyExecute(script1, key1, value1)
// pyexecute2 = PyExecute(script2, key2, value2)
// ...
// }
AnfNodePtr PyExecuteEliminater::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  auto cnode = dyn_cast<CNode>(node);
  constexpr auto inputs_size = 4;
  if (!IsPrimitiveCNode(node, prim::kPrimPyExecute) || cnode == nullptr || cnode->inputs().size() <= inputs_size) {
    return nullptr;
  }
  const auto &inputs = cnode->inputs();
  std::vector<AnfNodePtr> new_inputs;
  (void)std::copy(inputs.begin(), inputs.begin() + inputs_size, std::back_inserter(new_inputs));
  auto fg = cnode->func_graph();
  MS_EXCEPTION_IF_NULL(fg);
  auto new_pyexecute = fg->NewCNode(new_inputs);
  new_pyexecute->set_abstract(cnode->abstract());
  new_pyexecute->set_scope(cnode->scope());
  const auto params = fg->parameters();
  std::vector<AnfNodePtr> new_params;
  for (size_t idx = inputs_size; idx < cnode->inputs().size(); ++idx) {
    for (size_t index = 0; index < params.size(); ++index) {
      if (cnode->input(idx) == params[index]) {
        continue;
      }
      new_params.push_back(params[index]);
    }
  }
  if (new_params.size() != 0 && new_params.size() != params.size()) {
    fg->set_parameters(new_params);
  }
  return new_pyexecute;
}
}  // namespace mindspore::opt::irpass

