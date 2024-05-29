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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_GENERATOR_INPUT_HANDLER_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_GENERATOR_INPUT_HANDLER_H_

#include "frontend/operator/ops.h"
#include <algorithm>
#include "frontend/optimizer/irpass.h"

namespace mindspore {
namespace opt {
namespace irpass {
class GeneratorInputHandler : public OptimizerCaller {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto inputs = cnode->inputs();
    auto py_generator = std::find_if(inputs.begin(), inputs.end(), [](AnfNodePtr &node) {
      auto value = GetValuePtr(node);
      return value != nullptr && value->isa<parse::MsClassObject>();
    });
    if (py_generator != inputs.end()) {
      inputs.erase(py_generator);
    }
    cnode->set_inputs(inputs);
    return nullptr;
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_GENERATOR_INPUT_HANDLER_H_
