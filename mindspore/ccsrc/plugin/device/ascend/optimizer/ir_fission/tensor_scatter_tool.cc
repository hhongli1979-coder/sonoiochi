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
#include "plugin/device/ascend/optimizer/ir_fission/tensor_scatter_tool.h"
#include <string>
#include <memory>

namespace mindspore {
namespace opt {
CNodePtr CreateTensorMove(const FuncGraphPtr &graph, const CNodePtr &tensor_scatter_cnode) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(tensor_scatter_cnode);
  std::vector<AnfNodePtr> inputs = {NewValueNode(std::make_shared<Primitive>(kTensorMoveOpName)),
                                    tensor_scatter_cnode->input(1)};
  auto tensor_move = NewCNode(inputs, graph);
  MS_EXCEPTION_IF_NULL(tensor_move);
  tensor_move->set_scope(tensor_scatter_cnode->scope());
  tensor_move->set_abstract(tensor_scatter_cnode->abstract());
  AnfAlgo::SetNodeAttr(kAttrUseLocking, MakeValue(false), tensor_move);
  return tensor_move;
}

CNodePtr CreateScatterCNode(const FuncGraphPtr &graph, const CNodePtr &tensor_scatter_cnode,
                            const CNodePtr &tensor_move, std::string op_name) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(tensor_scatter_cnode);
  MS_EXCEPTION_IF_NULL(tensor_move);
  std::vector<AnfNodePtr> inputs = {NewValueNode(std::make_shared<Primitive>(op_name)), tensor_move,
                                    tensor_scatter_cnode->input(2), tensor_scatter_cnode->input(3)};
  auto scatter_cnode = NewCNode(inputs, graph);
  MS_EXCEPTION_IF_NULL(scatter_cnode);
  scatter_cnode->set_scope(tensor_scatter_cnode->scope());
  scatter_cnode->set_abstract(tensor_scatter_cnode->abstract());
  return scatter_cnode;
}
}  // namespace opt
}  // namespace mindspore
