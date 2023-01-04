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
#include "plugin/device/ascend/optimizer/format_type/insert_cast_for_transdata.h"
#include <memory>
#include <vector>
#include "plugin/device/ascend/optimizer/ascend_helper.h"
#include "backend/common/optimizer/helper.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "backend/common/session/kernel_graph.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace opt {
namespace {
CNodePtr InsertCastForTransDataInput(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(cnode);
  CheckCNodeInputSize(cnode, kTransOpInputTensorNum);
  std::vector<AnfNodePtr> new_inputs = {common::AnfAlgo::GetCNodePrimitiveNode(cnode)};
  size_t input_index = 0;
  auto cur_input = common::AnfAlgo::GetInputNode(cnode, input_index);
  MS_EXCEPTION_IF_NULL(cur_input);
  auto prev_node = common::AnfAlgo::GetPrevNodeOutput(cnode, input_index);
  const auto infer_type = common::AnfAlgo::GetOutputInferDataType(prev_node.first, prev_node.second);
  const std::string dev_fmt = AnfAlgo::GetInputFormat(cnode, input_index);
  const abstract::BaseShapePtr origin_shape = common::AnfAlgo::GetOutputDetailShape(prev_node.first, prev_node.second);
  TypeId input_type = kNumberTypeBool;
  TypeId output_type = kNumberTypeFloat16;
  auto cast =
    AddCastOpNodeToGraph(func_graph, cur_input, cnode, dev_fmt, input_type, output_type, origin_shape, infer_type);
  MS_EXCEPTION_IF_NULL(cast);
  cast->set_scope(cnode->scope());
  common::AnfAlgo::SetNodeAttr(kAttrVisited, MakeValue(true), cast);
  new_inputs.push_back(cast);

  auto kernel_graph = func_graph->cast<std::shared_ptr<session::KernelGraph>>();
  CNodePtr new_node = nullptr;
  if (kernel_graph == nullptr) {
    new_node = std::make_shared<CNode>(*cnode);
  } else {
    new_node = kernel_graph->NewCNode(cnode);
  }
  MS_EXCEPTION_IF_NULL(new_node);
  new_node->set_inputs(new_inputs);
  return new_node;
}

AnfNodePtr InsertCastForOutput(const FuncGraphPtr &func_graph, const CNodePtr &orig_cnode, const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(cnode);
  if (common::AnfAlgo::GetOutputTensorNum(cnode) != 1) {
    MS_LOG(EXCEPTION) << "TransData output num should be 1 but got " << common::AnfAlgo::GetOutputTensorNum(cnode);
  }
  MS_EXCEPTION_IF_NULL(cnode->Type());
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  const std::string dev_fmt = AnfAlgo::GetOutputFormat(cnode, 0);
  const abstract::BaseShapePtr origin_shape = common::AnfAlgo::GetOutputDetailShape(cnode, 0);
  const TypeId input_type = kNumberTypeFloat16;
  const TypeId output_type = kNumberTypeBool;
  // set new transdata dtype to fp16
  auto kernel_info = dynamic_cast<device::KernelInfo *>(cnode->kernel_info());
  MS_EXCEPTION_IF_NULL(kernel_info);
  auto build_info = kernel_info->GetMutableSelectKernelBuildInfo();
  MS_EXCEPTION_IF_NULL(build_info);
  build_info->SetOutputDeviceType(input_type, 0);

  auto replace_node = AddCastOpNodeToGraph(func_graph, cnode, orig_cnode, dev_fmt, input_type, output_type,
                                           origin_shape, input_type, AnfAlgo::GetOutputReshapeType(cnode, 0));
  MS_EXCEPTION_IF_NULL(replace_node);
  replace_node->set_scope(cnode->scope());
  common::AnfAlgo::SetNodeAttr(kAttrVisited, MakeValue(true), replace_node);
  if (kernel_graph != nullptr && kernel_graph->IsInternalOutput(cnode, 0)) {
    kernel_graph->ReplaceInternalOutput(cnode, replace_node);
  }
  return replace_node;
}
}  // namespace

const BaseRef InsertCastForTransData::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimTransData, Xs});
}

const AnfNodePtr InsertCastForTransData::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                 const EquivPtr &) const {
  if (func_graph == nullptr || node == nullptr || !AnfUtils::IsRealCNodeKernel(node)) {
    return nullptr;
  }

  if (node->Type() == nullptr || node->Type()->type_id() != kNumberTypeBool) {
    return nullptr;
  }

  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (common::AnfAlgo::HasNodeAttr(kAttrVisited, cnode)) {
    MS_LOG(DEBUG) << "Node op_name[" << kTransDataOpName << "] has visited.";
    return nullptr;
  }
  common::AnfAlgo::SetNodeAttr(kAttrVisited, MakeValue(true), cnode);
  // process input
  auto new_node = InsertCastForTransDataInput(func_graph, cnode);
  auto kernel_graph = func_graph->cast<std::shared_ptr<session::KernelGraph>>();
  if (kernel_graph != nullptr && kernel_graph->IsInternalOutput(node)) {
    kernel_graph->ReplaceInternalOutput(node, new_node);
  }
  // process output
  return InsertCastForOutput(func_graph, cnode, new_node);
}
}  // namespace opt
}  // namespace mindspore
