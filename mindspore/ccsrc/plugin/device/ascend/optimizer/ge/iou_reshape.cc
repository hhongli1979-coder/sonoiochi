/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/ge/iou_reshape.h"
#include <string>
#include <vector>
#include <algorithm>
#include <memory>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
constexpr size_t kIouOutDimNum = 2;

const BaseRef IOUReshape::DefinePattern() const {
  VarPtr x1 = std::make_shared<Var>();
  VarPtr x2 = std::make_shared<Var>();
  return VectorRef({prim::kPrimIOU, x1, x2});
}

ValueNodePtr CreateShapeNode(const ValuePtr &value_ptr) {
  MS_EXCEPTION_IF_NULL(value_ptr);
  auto new_node = std::make_shared<ValueNode>(value_ptr);
  MS_EXCEPTION_IF_NULL(new_node);
  auto value_abstract = value_ptr->ToAbstract();
  new_node->set_abstract(value_abstract);
  return new_node;
}

const AnfNodePtr IOUReshape::Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (GetBoolAttr(cnode, kAttrVisited)) {
    return nullptr;
  }

  auto shape_vec = common::AnfAlgo::GetOutputInferShape(node, 0);
  if (shape_vec.size() != kIouOutDimNum) {
    MS_LOG(EXCEPTION) << "IOU output0 dim size[" << shape_vec.size() << "] is not equal to " << kIouOutDimNum;
  }

  ShapeVector out_shape;
  out_shape.push_back(shape_vec[1]);
  out_shape.push_back(shape_vec[0]);
  auto shape_node = CreateShapeNode(MakeValue(shape_vec));
  std::vector<AnfNodePtr> inputs;
  (void)inputs.emplace_back(NewValueNode(std::make_shared<Primitive>(prim::kPrimIOU->name())));
  (void)inputs.emplace_back(cnode->input(kIndex1));
  (void)inputs.emplace_back(cnode->input(kIndex2));
  auto new_node = NewCNode(inputs, graph);
  common::AnfAlgo::SetOutputInferTypeAndShape({common::AnfAlgo::GetOutputInferDataType(node, 0)}, {out_shape},
                                              new_node.get());
  new_node->set_scope(node->scope());
  common::AnfAlgo::SetNodeAttr(kAttrVisited, MakeValue(true), new_node);
  auto abs = std::make_shared<abstract::AbstractTensor>(TypeIdToType(common::AnfAlgo::GetOutputInferDataType(node, 0)),
                                                        out_shape);
  new_node->set_abstract(abs);

  std::vector<AnfNodePtr> trans_inputs;
  auto prim = std::make_shared<Primitive>(prim::kPrimReshape->name());
  (void)trans_inputs.emplace_back(NewValueNode(prim));
  (void)trans_inputs.emplace_back(new_node);
  (void)trans_inputs.emplace_back(shape_node);
  auto reshape = NewCNode(trans_inputs, graph);
  common::AnfAlgo::SetOutputInferTypeAndShape({common::AnfAlgo::GetOutputInferDataType(node, 0)}, {shape_vec},
                                              reshape.get());
  auto abs1 = std::make_shared<abstract::AbstractTensor>(TypeIdToType(common::AnfAlgo::GetOutputInferDataType(node, 0)),
                                                         shape_vec);
  reshape->set_abstract(abs1);
  reshape->set_scope(node->scope());
  return reshape;
}
}  // namespace opt
}  // namespace mindspore
