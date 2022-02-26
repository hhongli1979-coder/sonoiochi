/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/ir_fission/tensor_scatter_update_fission.h"
#include <memory>
#include "plugin/device/ascend/optimizer/ir_fission/tensor_scatter_tool.h"

namespace mindspore {
namespace opt {
const BaseRef TensorScatterUpdateFission::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  auto prim = std::make_shared<Primitive>(kTensorScatterUpdateOpName);
  return VectorRef({prim, Xs});
}

const AnfNodePtr TensorScatterUpdateFission::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                     const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto tensor_scatter_update = node->cast<CNodePtr>();
  constexpr size_t INPUT_NUM = 4;
  if (tensor_scatter_update == nullptr || tensor_scatter_update->size() != INPUT_NUM) {
    return nullptr;
  }
  auto tensor_move = CreateTensorMove(func_graph, tensor_scatter_update);
  return CreateScatterCNode(func_graph, tensor_scatter_update, tensor_move, kScatterNdUpdateOpName);
}
}  // namespace opt
}  // namespace mindspore
