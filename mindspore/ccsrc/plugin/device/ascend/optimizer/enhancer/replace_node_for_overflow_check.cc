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

#include "plugin/device/ascend/optimizer/enhancer/replace_node_for_overflow_check.h"
#include <memory>
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
namespace {
int64_t kNPUShape = 8;
constexpr auto kSplitOverFlow = "split_overflow";
constexpr auto kLayerOverFlow = "layer_overflow";
constexpr auto kGraphOverFlow = "graph_overflow";
constexpr auto kMixLayerStatusParameter = "mix_layer_status";
constexpr auto kDynamicLossScale = "_DynamicLossScale";
constexpr auto kIsFirstSeq = "is_first_seq";
constexpr auto kNeedOverflowCheck = "need_overflow_check";
constexpr auto kOverflowGroupStart = "overflow_group_start";
constexpr auto kOverflowGroupEnd = "overflow_group_end";
constexpr auto kMulIndex = 1;
constexpr auto kAssignIndex = 2;
}  // namespace

const BaseRef ReplaceNodeForOverflowCheck::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  VectorRef assign = VectorRef({prim::kPrimAssign, Xs});
  return assign;
}

const AnfNodePtr ReplaceNodeForOverflowCheck::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                      const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = utils::cast<CNodePtr>(node);
  MS_EXCEPTION_IF_NULL(cnode);
  if (!common::AnfAlgo::GetBooleanAttr(cnode, kNeedOverflowCheck)) {
    return nullptr;
  }
  common::AnfAlgo::SetNodeAttr(kNeedOverflowCheck, MakeValue(false), node);
  bool is_first_seq = common::AnfAlgo::GetBooleanAttr(cnode, kIsFirstSeq);

  auto npu_alloc_cnode = CreateNPUAllocStatus(func_graph);
  CNodePtr npu_clear_cnode;
  if (is_first_seq) {
    npu_clear_cnode = CreateNPUClearStatus(func_graph, npu_alloc_cnode);
  } else {
    auto npu_get_cnode = CreateNPUGetFloatStatus(func_graph, npu_alloc_cnode);
    auto npu_get_depend = MakeDepend(func_graph, npu_get_cnode, node);
    auto assign_add_cnode = CreateAssignAdd(func_graph, npu_get_depend, cnode);
    auto npu_alloc_cnode2 = CreateNPUAllocStatus(func_graph);
    auto npu_alloc_conde2_depend = MakeDepend(func_graph, npu_alloc_cnode2, assign_add_cnode);
    npu_clear_cnode = CreateNPUClearStatus(func_graph, npu_alloc_conde2_depend);
  }
  common::AnfAlgo::SetNodeAttr(kOverflowGroupStart, MakeValue(true), node);
  common::AnfAlgo::SetNodeAttr(kOverflowGroupEnd, MakeValue(true), npu_clear_cnode);
  return npu_clear_cnode;
}

CNodePtr ReplaceNodeForOverflowCheck::MakeDepend(const FuncGraphPtr &func_graph, const AnfNodePtr &origin,
                                                 const AnfNodePtr &input) const {
  auto depend = NewValueNode(prim::kPrimDepend);
  auto depend_cnode = static_cast<session::KernelGraph *>(func_graph.get())->NewCNode({depend, origin, input});
  depend_cnode->set_abstract(origin->abstract());
  return depend_cnode;
}

CNodePtr ReplaceNodeForOverflowCheck::CreateNPUAllocStatus(const FuncGraphPtr &func_graph) const {
  auto npu_alloc_primitive = std::make_shared<Primitive>(kNPUAllocFloatStatusOpName);
  std::vector<AnfNodePtr> npu_alloc_inputs = {NewValueNode(npu_alloc_primitive)};
  auto npu_alloc_cnode = func_graph->NewCNode(npu_alloc_inputs);
  MS_EXCEPTION_IF_NULL(npu_alloc_cnode);
  npu_alloc_cnode->set_scope(kDefaultScope);
  ShapeVector npu_output_shape = {kNPUShape};
  common::AnfAlgo::SetOutputInferTypeAndShape({kNumberTypeFloat32}, {npu_output_shape}, npu_alloc_cnode.get());
  MS_EXCEPTION_IF_NULL(npu_alloc_cnode);
  common::AnfAlgo::SetNodeAttr(kGraphOverFlow, MakeValue(true), npu_alloc_cnode);
  return npu_alloc_cnode;
}

CNodePtr ReplaceNodeForOverflowCheck::CreateNPUClearStatus(const FuncGraphPtr &func_graph,
                                                           const CNodePtr &npu_alloc_cnode) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(npu_alloc_cnode);
  auto npu_clear_primitive = std::make_shared<Primitive>(kNPUClearFloatStatusOpName);
  std::vector<AnfNodePtr> npu_clear_inputs = {NewValueNode(npu_clear_primitive), npu_alloc_cnode};
  auto npu_clear_cnode = func_graph->NewCNode(npu_clear_inputs);
  MS_EXCEPTION_IF_NULL(npu_clear_cnode);
  npu_alloc_cnode->set_scope(kDefaultScope);
  npu_clear_cnode->set_abstract(npu_alloc_cnode->abstract());
  common::AnfAlgo::SetNodeAttr(kGraphOverFlow, MakeValue(true), npu_clear_cnode);
  return npu_clear_cnode;
}

CNodePtr ReplaceNodeForOverflowCheck::CreateNPUGetFloatStatus(const FuncGraphPtr &func_graph,
                                                              CNodePtr npu_alloc_cnode) const {
  auto npu_get_primitive = std::make_shared<Primitive>(kNPUGetFloatStatusOpName);
  std::vector<AnfNodePtr> npu_get_inputs = {NewValueNode(npu_get_primitive), npu_alloc_cnode};
  auto npu_get_cnode = func_graph->NewCNode(npu_get_inputs);
  MS_EXCEPTION_IF_NULL(npu_get_cnode);
  npu_alloc_cnode->set_scope(kDefaultScope);
  npu_get_cnode->set_abstract(npu_alloc_cnode->abstract());
  MS_EXCEPTION_IF_NULL(npu_get_cnode);
  common::AnfAlgo::SetNodeAttr(kGraphOverFlow, MakeValue(true), npu_get_cnode);
  return npu_get_cnode;
}

kernel::KernelBuildInfo::KernelBuildInfoBuilder ReplaceNodeForOverflowCheck::CreateMngKernelBuilder(
  const std::vector<std::string> &formats, const std::vector<TypeId> &type_ids) const {
  kernel::KernelBuildInfo::KernelBuildInfoBuilder selected_kernel_builder;
  selected_kernel_builder.SetInputsFormat(formats);
  selected_kernel_builder.SetInputsDeviceType(type_ids);
  selected_kernel_builder.SetFusionType(kernel::FusionType::OPAQUE);
  selected_kernel_builder.SetProcessor(kernel::Processor::AICORE);
  selected_kernel_builder.SetKernelType(KernelType::RT_KERNEL);
  return selected_kernel_builder;
}

CNodePtr ReplaceNodeForOverflowCheck::CreateAssign(const FuncGraphPtr &func_graph, const AnfNodePtr &specify_para,
                                                   const AnfNodePtr &node) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(specify_para);

  std::vector<float> reset(kNPUShape, 0.0);
  ShapeVector reset_shape({kNPUShape});
  auto shp_buf_size = sizeof(float) * reset.size();
  auto reset_tensor = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, reset_shape, reset.data(), shp_buf_size);
  auto reset_value_node = std::make_shared<ValueNode>(reset_tensor);
  MS_EXCEPTION_IF_NULL(reset_value_node);
  reset_value_node->set_abstract(specify_para->abstract());
  func_graph->AddValueNode(reset_value_node);

  auto kernel_info = std::make_shared<device::KernelInfo>();
  MS_EXCEPTION_IF_NULL(kernel_info);
  reset_value_node->set_kernel_info(kernel_info);
  kernel::KernelBuildInfo::KernelBuildInfoBuilder builder1;
  builder1.SetOutputsFormat({kOpFormat_DEFAULT});
  builder1.SetOutputsDeviceType({kNumberTypeFloat32});
  AnfAlgo::SetSelectKernelBuildInfo(builder1.Build(), reset_value_node.get());

  auto assign_primitive = std::make_shared<Primitive>(kAssignOpName);
  std::vector<AnfNodePtr> assign_inputs = {NewValueNode(assign_primitive), specify_para, reset_value_node};
  auto assign_cnode = func_graph->NewCNode(assign_inputs);
  MS_EXCEPTION_IF_NULL(assign_cnode);
  assign_cnode->set_scope(kDefaultScope);
  assign_cnode->set_abstract(specify_para->abstract());
  ShapeVector assign_output_shape = {kNPUShape};
  common::AnfAlgo::SetOutputInferTypeAndShape({kNumberTypeFloat32}, {assign_output_shape}, assign_cnode.get());

  return assign_cnode;
}

CNodePtr ReplaceNodeForOverflowCheck::CreateAssignAdd(const FuncGraphPtr &func_graph, const CNodePtr &npu_cnode,
                                                      const AnfNodePtr &specify_para) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(npu_cnode);
  MS_EXCEPTION_IF_NULL(specify_para);
  auto assign_add_primitive = std::make_shared<Primitive>(kAssignAddOpName);
  std::vector<AnfNodePtr> assign_add_inputs = {NewValueNode(assign_add_primitive), specify_para, npu_cnode};
  auto assign_add_cnode = func_graph->NewCNode(assign_add_inputs);
  MS_EXCEPTION_IF_NULL(assign_add_cnode);
  assign_add_cnode->set_scope(kDefaultScope);
  assign_add_cnode->set_abstract(specify_para->abstract());

  kernel::KernelBuildInfo::KernelBuildInfoBuilder selected_kernel_builder = CreateMngKernelBuilder(
    {kOpFormat_DEFAULT, kOpFormat_DEFAULT}, {TypeId::kNumberTypeFloat32, TypeId::kNumberTypeFloat32});
  selected_kernel_builder.SetOutputsFormat({kOpFormat_DEFAULT});
  selected_kernel_builder.SetOutputsDeviceType({kNumberTypeFloat32});
  common::AnfAlgo::SetNodeAttr(kGraphOverFlow, MakeValue(true), assign_add_cnode);
  return assign_add_cnode;
}
}  // namespace opt
}  // namespace mindspore