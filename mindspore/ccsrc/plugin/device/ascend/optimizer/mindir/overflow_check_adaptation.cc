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

#include "plugin/device/ascend/optimizer/mindir/overflow_check_adaptation.h"

#include "string"
#include "vector"
#include "algorithm"
#include "memory"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
const BaseRef NPUAllocFloatStatusAdaptation::DefinePattern() const {
  VectorRef pattern({prim::kPrimNPUAllocFloatStatus});
  return pattern;
}

const AnfNodePtr NPUAllocFloatStatusAdaptation::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                        const EquivPtr &) const {
  MS_LOG(INFO) << "NPUAlloc Process for " << node->fullname_with_scope();
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto output_node = common::AnfAlgo::GetAllOutput(utils::cast<CNodePtr>(node)).at(0);
  MS_EXCEPTION_IF_NULL(output_node);
  output_node->set_abstract(std::make_shared<abstract::AbstractNone>());
  return node;
}

const BaseRef NPUClearFloatStatusAdaptation::DefinePattern() const {
  VarPtr X = std::make_shared<Var>();
  VectorRef pattern({prim::kPrimNPUClearFloatStatus, X});
  return pattern;
}

const AnfNodePtr NPUClearFloatStatusAdaptation::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                        const EquivPtr &) const {
  MS_LOG(INFO) << "NPUClear Process for " << node->fullname_with_scope();
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  // convert the former depend node
  auto depend_node = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(node), 0);
  MS_EXCEPTION_IF_NULL(depend_node);
  AnfNodePtrList none_input = {NewValueNode(kNone)};
  none_input.at(0)->set_abstract(std::make_shared<abstract::AbstractNone>());
  auto depend_none_input = none_input.at(0);
  depend_none_input->set_abstract(std::make_shared<abstract::AbstractNone>());
  depend_none_input->set_scope(node->scope());
  common::AnfAlgo::SetNodeInput(utils::cast<CNodePtr>(depend_node), depend_none_input, 0);
  depend_node->set_abstract(std::make_shared<abstract::AbstractNone>());
  auto depend_none_output = common::AnfAlgo::GetAllOutput(depend_node).at(0);
  MS_EXCEPTION_IF_NULL(depend_none_output);
  depend_none_output->set_abstract(std::make_shared<abstract::AbstractNone>());

  auto type_id = common::AnfAlgo::GetOutputInferDataType(node, 0);
  auto shape_vec = common::AnfAlgo::GetOutputInferShape(node, 0);
  AnfNodePtrList inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimNPUClearFloatStatusV2->name())),
                           depend_node};

  auto new_node = NewCNode(inputs, graph);
  common::AnfAlgo::SetOutputInferTypeAndShape({type_id}, {shape_vec}, new_node.get());
  new_node->set_abstract(std::make_shared<abstract::AbstractNone>());
  new_node->set_scope(node->scope());

  return new_node;
}

const BaseRef NPUGetFloatStatusAdaptation::DefinePattern() const {
  VarPtr X = std::make_shared<Var>();
  VarPtr X1 = std::make_shared<Var>();
  // VectorRef pattern0({prim::kPrimNPUGetFloatStatus, X});
  VectorRef npu_get({prim::kPrimNPUGetFloatStatus, X});
  VectorRef pattern({prim::kPrimDepend, X1, npu_get});
  return pattern;
}

const AnfNodePtr NPUGetFloatStatusAdaptation::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                      const EquivPtr &) const {
  MS_LOG(WARNING) << "kPrimNPUGetFloatStatusV2 Process for " << node->fullname_with_scope();
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);

  auto node_ori_input = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(node), 0);
  auto npu_get_v1 = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(node), 1);
  MS_EXCEPTION_IF_NULL(node_ori_input);
  MS_EXCEPTION_IF_NULL(npu_get_v1);

  auto depend_node = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(npu_get_v1), 0);
  MS_EXCEPTION_IF_NULL(depend_node);
  depend_node->set_abstract(std::make_shared<abstract::AbstractNone>());
  auto depend_none_output = common::AnfAlgo::GetAllOutput(depend_node).at(0);
  MS_EXCEPTION_IF_NULL(depend_none_output);
  depend_none_output->set_abstract(std::make_shared<abstract::AbstractNone>());

  auto type_id = kNumberTypeInt32;
  auto shape_vec = common::AnfAlgo::GetOutputInferShape(npu_get_v1, 0);
  std::vector<AnfNodePtr> inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimNPUGetFloatStatusV2->name())),
                                    depend_node};
  auto npu_get_v2 = NewCNode(inputs, graph);
  common::AnfAlgo::SetOutputInferTypeAndShape({type_id}, {shape_vec}, npu_get_v2.get());

  std::vector<AnfNodePtr> inputs_cast = {NewValueNode(std::make_shared<Primitive>(prim::kPrimCast->name())),
                                         npu_get_v2};
  auto cast = NewCNode(inputs_cast, graph);
  common::AnfAlgo::SetNodeAttr(kAttrDstType, kFloat32, cast);
  common::AnfAlgo::SetNodeAttr(kIsBackendCast, MakeValue(true), cast);
  auto abs = std::make_shared<abstract::AbstractTensor>(TypeIdToType(kNumberTypeFloat32), shape_vec);
  cast->set_abstract(abs);
  cast->set_scope(node->scope());

  common::AnfAlgo::SetNodeInput(utils::cast<CNodePtr>(node), cast, 0);
  common::AnfAlgo::SetNodeInput(utils::cast<CNodePtr>(node), node_ori_input, 1);
  TypeId origin_type = common::AnfAlgo::GetOutputInferDataType(cast, 0);
  auto origin_shape = common::AnfAlgo::GetOutputInferShape(cast, 0);
  common::AnfAlgo::SetOutputInferTypeAndShape({origin_type}, {origin_shape}, node.get());

  return node;
}
}  // namespace opt
}  // namespace mindspore
