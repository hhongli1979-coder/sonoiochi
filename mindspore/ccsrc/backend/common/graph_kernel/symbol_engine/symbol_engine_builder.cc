/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "backend/common/graph_kernel/symbol_engine/symbol_engine_builder.h"

namespace mindspore::graphkernel {
bool SymbolEngineBuilder::Run(const FuncGraphPtr &func_graph) {
  auto todos = TopoSort(func_graph->output());
  bool changed = false;
  for (auto &node : todos) {
    auto fg = GetCNodeFuncGraph(node);
    if (fg != nullptr && fg->has_attr(FUNC_GRAPH_ATTR_SHAPE_PACKET)) {
      auto engine = std::make_shared<symbolshape::SymbolEngineImpl>(fg->ToString());
      engine->Build(fg);
      fg->set_attr(kAttrSymbolEngine, engine);
      changed = true;
    }
  }
  return changed;
}
}  // namespace mindspore::graphkernel
