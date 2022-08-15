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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/graph_modify/graph_modify.h"
#include <vector>
#include <set>
#include <string>
#include <memory>
#include <functional>
#include "utils/anf_utils.h"
#include "ir/graph_utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "backend/common/optimizer/helper.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/phony_node.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/shape_transform.h"
#include "plugin/device/ascend/optimizer/ffts_plus/checker/checker.h"
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_util.h"

namespace mindspore {
namespace opt {
GraphModify::GraphModify(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib,
                         const FFTSCutPlanInfo &cut_plan_info) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(knowledge_lib);
  graph_ = graph;
  knowledge_lib_ = knowledge_lib;
  cut_plan_info_map_ = cut_plan_info;
}

void GraphModify::ModifyGraph() {
  std::vector<CNodePtr> auto_nodes;
  std::vector<CNodePtr> manual_nodes;
  GetAutoAndManualNodesWithBackwardSort(&auto_nodes, &manual_nodes);
  // infer slice shape
  auto infer_shape = std::make_shared<InferShape>();
  infer_shape->InferShapeForFFTS(graph_, manual_nodes, knowledge_lib_, cut_plan_info_map_, &node_slice_info_map_);
  // slice nodes
  SliceGraphNodes(graph_, knowledge_lib_);
}

void GraphModify::GetAutoAndManualNodes(std::vector<CNodePtr> *auto_nodes, std::vector<CNodePtr> *manual_nodes) {
  if (auto_nodes == nullptr || manual_nodes == nullptr) {
    return;
  }

  const auto &node_list = TopoSort(graph_->get_return());
  for (auto &node : node_list) {
    if (!node->isa<CNode>()) {
      continue;
    }
    FFTSNodeInfo node_info;
    if (!knowledge_lib_->GetNodeInfo(node->fullname_with_scope(), &node_info)) {
      continue;
    }
    if (!CheckKnowledgeLibNodeInfo(node_info, node)) {
      continue;
    }
    if (cut_plan_info_map_.find(node->fullname_with_scope()) == cut_plan_info_map_.end()) {
      continue;
    }
    if (node_info.ffts_mode == ThreadMode::kThreadAuto) {
      auto_nodes->push_back(node->cast<CNodePtr>());
    } else if (node_info.ffts_mode == ThreadMode::kThreadManual) {
      manual_nodes->push_back(node->cast<CNodePtr>());
    }
  }
}

void GraphModify::GetAutoAndManualNodesWithBackwardSort(std::vector<CNodePtr> *auto_nodes,
                                                        std::vector<CNodePtr> *manual_nodes) {
  GetAutoAndManualNodes(auto_nodes, manual_nodes);
  std::reverse(auto_nodes->begin(), auto_nodes->end());
  std::reverse(manual_nodes->begin(), manual_nodes->end());
}

void GraphModify::SliceGraphNodes(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(knowledge_lib);
  MS_LOG(INFO) << "Start slice nodes for graph " << graph->graph_id() << ".";
  auto nodes = TopoSort(graph->get_return());
  // slice all real cnode
  for (auto &node : nodes) {
    MS_EXCEPTION_IF_NULL(node);
    if (AnfUtils::IsRealCNodeKernel(node)) {
      auto cnode = node->cast<CNodePtr>();
      if (node_slice_info_map_.count(cnode) == 0) {
        auto node_slice_info = std::make_shared<NodeSliceInfo>();
        node_slice_info->Init(cnode);
        (void)node_slice_info_map_.emplace(cnode, node_slice_info);
      }
      SliceNodeWithPhony(cnode, graph, knowledge_lib);
    }
  }
  MS_LOG(INFO) << "End slice nodes for graph " << graph->graph_id() << ".";
}

void GraphModify::SliceNodeWithPhony(const CNodePtr &node, const KernelGraphPtr &graph,
                                     const FFTSKnowledgeLibPtr &knowledge_lib) {
  MS_EXCEPTION_IF_NULL(node);
  if (node_slice_info_map_.find(node) == node_slice_info_map_.end()) {
    return;
  }
  auto slice_info = node_slice_info_map_[node];
  size_t slice_num = slice_info->slice_num();
  std::vector<AnfNodePtrList> input_slice_nodes;
  bool is_first_node = GetInputSliceNodesWithPhony(node, graph, slice_num, slice_info, &input_slice_nodes);

  if (slice_num == 1) {
    return;
  }
  MS_LOG(INFO) << "Slice node [" << node->fullname_with_scope() << "] with slice size " << slice_num;
  std::vector<AnfNodePtr> slice_nodes;
  for (size_t slice_idx = 0; slice_idx < slice_num; ++slice_idx) {
    std::vector<AnfNodePtr> slice_node_inputs = {CopyPrimNodeWithAttrs(node)};
    std::for_each(input_slice_nodes.begin(), input_slice_nodes.end(),
                  [slice_idx, &slice_node_inputs](const std::vector<AnfNodePtr> slice_innodes) {
                    slice_node_inputs.push_back(slice_innodes.at(slice_idx));
                  });
    auto slice_node = NewCNode(slice_node_inputs, graph, {node});
    SetAbstractAndScopeForSliceNode(node, slice_node, slice_info, slice_idx);
    KernelSelectForSliceNode(node, slice_node->cast<CNodePtr>());
    SetPreCompileInfoForSliceNode(node, slice_node->cast<CNodePtr>());
    slice_nodes.push_back(slice_node);
  }
  SetThreadSliceInfoForSliceNodes(node, slice_nodes, slice_info, knowledge_lib, is_first_node);
  // TODO(ycj): process next UpdateState with slice nodes

  ReplaceOutputWithPhony(node, graph, slice_nodes, slice_info);
}

bool GraphModify::GetInputSliceNodesWithPhony(const CNodePtr &node, const KernelGraphPtr &graph, size_t slice_num,
                                              const NodeSliceInfoPtr &slice_info,
                                              std::vector<AnfNodePtrList> *input_slice_nodes) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  size_t input_size = node->size();
  bool is_first_node = false;
  for (size_t input_idx = 0; input_idx < input_num; ++input_idx) {
    auto input = node->input(input_idx + 1);
    auto real_input = common::AnfAlgo::VisitKernelWithReturnType(input, 0);
    auto input_tensor_slice = slice_info->GetInputTensorSlice(input_idx);
    size_t cut_num = input_tensor_slice->GetCutNum();
    std::vector<AnfNodePtr> input_slices;
    if (cut_num == 1) {
      input_slices = std::vector<AnfNodePtr>(slice_num, input);
    } else {
      FFTSNodeInfo node_info;
      uint32_t scope_id = 0;
      if (knowledge_lib_->GetNodeInfo(node->fullname_with_scope(), &node_info)) {
        scope_id = node_info.scope_id;
      }
      input_slices = CreatePhonySplitWithGetItemList(real_input, input, graph, input_tensor_slice, slice_num, scope_id);
    }
    // add monad input
    for (size_t i = input_num + 1; i < input_size; ++i) {
      input_slices.push_back(node->input(i));
    }
    input_slice_nodes->push_back(input_slices);
  }
  return is_first_node;
}

void GraphModify::ReplaceOutputWithPhony(const CNodePtr &node, const KernelGraphPtr &graph,
                                         const std::vector<AnfNodePtr> &slice_nodes,
                                         const NodeSliceInfoPtr &slice_info) {
  if (slice_nodes.empty()) {
    return;
  }
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(node);
  if (output_num == 1) {
    auto phony_concat = CreatePhonyConcat({node, 0}, graph, slice_info, slice_nodes);
    manager->Replace(node, phony_concat);
    return;
  }

  std::vector<AnfNodePtrList> concat_inputs_list(output_num, std::vector<AnfNodePtr>{});
  for (const auto &slice_node : slice_nodes) {
    std::vector<AnfNodePtr> get_item_list;
    CreateMultipleOutputsOfAnfNode(graph, slice_node, output_num, &get_item_list);
    for (size_t output_idx = 0; output_idx < output_num; ++output_idx) {
      concat_inputs_list[output_idx].push_back(get_item_list[output_idx]);
    }
  }
  std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimMakeTuple->name()))};
  for (size_t output_idx = 0; output_idx < output_num; ++output_idx) {
    auto phony_concat = CreatePhonyConcat({node, output_idx}, graph, slice_info, concat_inputs_list[output_idx]);
    make_tuple_inputs.push_back(phony_concat);
  }
  auto make_tuple = graph->NewCNode(make_tuple_inputs);
  make_tuple->set_abstract(node->abstract());
  make_tuple->set_scope(node->scope());
  common::AnfAlgo::CopyNodeAttr(kAttrThreadScopeId, slice_nodes[0], make_tuple);
  manager->Replace(node, make_tuple);
}

// TODO(lqk/ycj): using pass elimanate phonysplit/phonyconcat
void GraphModify::SliceNode(const CNodePtr &node, const KernelGraphPtr &graph,
                            const FFTSKnowledgeLibPtr &knowledge_lib) {
  MS_EXCEPTION_IF_NULL(node);
  if (node_slice_info_map_.find(node) == node_slice_info_map_.end()) {
    return;
  }
  auto slice_info = node_slice_info_map_[node];
  size_t slice_num = slice_info->slice_num();
  std::vector<AnfNodePtrList> input_slice_nodes;
  bool is_first_node = GetInputSliceNodes(node, graph, slice_num, slice_info, &input_slice_nodes);

  std::vector<AnfNodePtr> slice_nodes;
  if (slice_num == 1) {
    // not sliced, just replace input
    MS_LOG(INFO) << "Node [" << node->fullname_with_scope() << "]'s slice size is " << slice_num;
    for (size_t input_idx = 0; input_idx < input_slice_nodes.size(); ++input_idx) {
      auto manager = graph->manager();
      MS_EXCEPTION_IF_NULL(manager);
      manager->SetEdge(node, input_idx + 1, input_slice_nodes[input_idx].at(0));
    }
    slice_nodes.push_back(node);
  } else {
    MS_LOG(INFO) << "Slice node [" << node->fullname_with_scope() << "] with slice size " << slice_num;
    for (size_t slice_idx = 0; slice_idx < slice_num; ++slice_idx) {
      std::vector<AnfNodePtr> slice_node_inputs = {CopyPrimNodeWithAttrs(node)};
      std::for_each(input_slice_nodes.begin(), input_slice_nodes.end(),
                    [slice_idx, &slice_node_inputs](const std::vector<AnfNodePtr> slice_innodes) {
                      slice_node_inputs.push_back(slice_innodes.at(slice_idx));
                    });
      auto slice_node = NewCNode(slice_node_inputs, graph, {node});
      SetAbstractAndScopeForSliceNode(node, slice_node, slice_info, slice_idx);
      KernelSelectForSliceNode(node, slice_node->cast<CNodePtr>());
      SetPreCompileInfoForSliceNode(node, slice_node->cast<CNodePtr>());
      slice_nodes.push_back(slice_node);
    }
    SetThreadSliceInfoForSliceNodes(node, slice_nodes, slice_info, knowledge_lib, is_first_node);
  }
  slice_info->SetSliceNodes(slice_nodes);
}

bool GraphModify::GetInputSliceNodes(const CNodePtr &node, const KernelGraphPtr &graph, size_t slice_num,
                                     const NodeSliceInfoPtr &slice_info,
                                     std::vector<AnfNodePtrList> *input_slice_nodes) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  bool is_first_node = false;
  for (size_t input_idx = 0; input_idx < input_num; ++input_idx) {
    auto real_input = common::AnfAlgo::VisitKernelWithReturnType(node->input(input_idx + 1), 0);
    // parameter not sliced. TODO: if parameter need to slice
    if (!AnfUtils::IsRealCNodeKernel(real_input.first)) {
      (void)input_slice_nodes->emplace_back(slice_num, real_input.first);
      continue;
    }
    auto innode_slice_info = node_slice_info_map_.at(real_input.first);
    auto innode_slice_nodes = innode_slice_info->GetSliceNodesByOutputIdx(real_input.second);
    size_t innode_slice_num = innode_slice_info->slice_num();
    if (innode_slice_num == 1 && slice_num > 1) {
      // 1 to n
      auto input_tensor_slice = slice_info->GetInputTensorSlice(input_idx);
      size_t cut_num = input_tensor_slice->GetCutNum();
      if (cut_num == 1) {
        (void)input_slice_nodes->emplace_back(slice_num, innode_slice_nodes[0]);
      } else if (cut_num == slice_num) {
        // TODO(lqk/ycj): Insert offset
        FFTSNodeInfo node_info;
        uint32_t scope_id = 0;
        if (knowledge_lib_->GetNodeInfo(node->fullname_with_scope(), &node_info)) {
          scope_id = node_info.scope_id;
        }
        auto get_item_list = CreatePhonySplitWithGetItemList(real_input, innode_slice_nodes[0], graph,
                                                             input_tensor_slice, slice_num, scope_id);
        (void)input_slice_nodes->push_back(get_item_list);
      } else {
        MS_LOG(EXCEPTION) << "For node[" << node->fullname_with_scope() << "], the cut num [" << cut_num
                          << "] of input " << input_idx << " is not equal to slice num [" << slice_num << "] or 1.";
      }
      is_first_node = true;
    } else if (innode_slice_num > 1 && slice_num == 1) {
      // n to 1
      auto phony_concat = innode_slice_info->GetPhonyConcatByOutputIdx(real_input.second);
      if (phony_concat == nullptr) {
        phony_concat = CreatePhonyConcat(real_input, graph, innode_slice_info, innode_slice_nodes);
      }
      (void)input_slice_nodes->emplace_back(slice_num, phony_concat);
    } else if (innode_slice_num == slice_num) {
      // n to n
      input_slice_nodes->push_back(innode_slice_nodes);
    } else {
      MS_LOG(EXCEPTION) << "Only support 1_to_n, n_to_1 or n_to_n circumstances, bug got input node slice num:"
                        << innode_slice_num << ", self slice num: " << slice_num;
    }
  }
  return is_first_node;
}

void GraphModify::SetAbstractAndScopeForSliceNode(const CNodePtr &orig_node, const AnfNodePtr &slice_node,
                                                  const NodeSliceInfoPtr &slice_info, size_t slice_idx) {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(slice_node);
  MS_EXCEPTION_IF_NULL(slice_info);
  MS_EXCEPTION_IF_NULL(orig_node->scope());
  // set scope
  auto orig_scope_name = orig_node->scope()->name();
  auto node_name = common::AnfAlgo::GetCNodeName(orig_node);
  std::string new_scope_name = orig_scope_name + "/" + node_name + "-slice" + std::to_string(slice_idx);
  slice_node->set_scope(std::make_shared<Scope>(new_scope_name));
  // set abstract
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(orig_node);
  std::vector<TypeId> types;
  std::vector<std::vector<int64_t>> shapes;
  for (size_t i = 0; i < output_num; ++i) {
    types.push_back(common::AnfAlgo::GetOutputInferDataType(orig_node, i));
    auto tensor_slice_info = slice_info->GetOutputTensorSlice(i);
    auto output_shape = common::AnfAlgo::GetOutputInferShape(orig_node, i);
    if (tensor_slice_info->GetCutNum() != 1) {
      auto device_shape = slice_info->GetOutputShape(i, slice_idx);
      auto format = AnfAlgo::GetOutputFormat(orig_node, i);
      auto shape_transform = ShapeTransform{format, kOpFormat_DEFAULT, device_shape, output_shape};
      if (!TuneShapeTransform::GetInstance().Progress(&shape_transform)) {
        MS_LOG(EXCEPTION) << "Call TuneShapeTransform Progress failed for slice node "
                          << slice_node->fullname_with_scope() << ", output index: " << i;
      }
      output_shape = shape_transform.dst_shape;
    }
    shapes.push_back(std::move(output_shape));
  }
  common::AnfAlgo::SetOutputInferTypeAndShape(types, shapes, slice_node.get());
}

void GraphModify::KernelSelectForSliceNode(const CNodePtr &orig_node, const CNodePtr &slice_node) {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(slice_node);
  auto kernel_select = std::make_shared<KernelSelect>();
  kernel_select->SelectKernel(slice_node);
  // process trans op format
  const std::set<std::string> trans_op_set{kTransDataOpName, kTransDataRNNOpName, kTransposeOpName,
                                           kTransposeNODOpName};
  auto node_name = common::AnfAlgo::GetCNodeName(orig_node);
  if (trans_op_set.count(node_name) != 0) {
    auto ori_build_info = AnfAlgo::GetSelectKernelBuildInfo(slice_node);
    MS_EXCEPTION_IF_NULL(ori_build_info);
    auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>(ori_build_info);
    MS_EXCEPTION_IF_NULL(builder);
    auto input_format = AnfAlgo::GetInputFormat(orig_node, 0);
    auto output_format = AnfAlgo::GetOutputFormat(orig_node, 0);
    if (node_name == kTransposeNODOpName) {
      builder->SetInputsFormat({input_format, kOpFormat_DEFAULT});
    } else {
      builder->SetInputsFormat({input_format});
    }
    builder->SetOutputsFormat({output_format});
    AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), slice_node.get());
  }
  // process cast datatype
  if (node_name == kCastOpName) {
    auto ori_build_info = AnfAlgo::GetSelectKernelBuildInfo(slice_node);
    MS_EXCEPTION_IF_NULL(ori_build_info);
    auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>(ori_build_info);
    MS_EXCEPTION_IF_NULL(builder);
    builder->SetInputsDeviceType({AnfAlgo::GetInputDeviceDataType(orig_node, 0)});
    builder->SetOutputsDeviceType({AnfAlgo::GetOutputDeviceDataType(orig_node, 0)});
    AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), slice_node.get());
  }
}

void GraphModify::SetPreCompileInfoForSliceNode(const CNodePtr &orig_node, const CNodePtr &slice_node) {
  AnfAlgo::SetCoreType(slice_node, AnfAlgo::GetCoreType(orig_node));
  AnfAlgo::SetFusionType(slice_node, AnfAlgo::GetFusionType(orig_node));
}

void GraphModify::SetThreadSliceInfoForSliceNodes(const CNodePtr &node, const std::vector<AnfNodePtr> &slice_nodes,
                                                  const NodeSliceInfoPtr &slice_info,
                                                  const FFTSKnowledgeLibPtr &knowledge_lib, bool is_first_node) {
  FFTSNodeInfo node_info;
  if (!knowledge_lib->GetNodeInfo(node->fullname_with_scope(), &node_info)) {
    return;
  }
  ThreadSliceInfo thread_slice_info;
  // set basic info
  thread_slice_info.thread_mode = node_info.ffts_mode;
  thread_slice_info.thread_scope_id = node_info.scope_id;
  thread_slice_info.is_first_node = is_first_node;
  thread_slice_info.is_last_node = false;
  thread_slice_info.orig_node = node->fullname_with_scope();
  thread_slice_info.slice_num = slice_info->slice_num();
  thread_slice_info.window_size = node_info.window_size;

  // set input and output info
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(node);
  (void)thread_slice_info.input_shapes.emplace({});
  (void)thread_slice_info.output_shapes.emplace({});
  (void)thread_slice_info.input_tensor_slices.emplace({});
  (void)thread_slice_info.output_tensor_slices.emplace({});
  for (size_t slice_idx = 0; slice_idx < slice_nodes.size(); ++slice_idx) {
    thread_slice_info.slice_id = slice_idx;
    // set input shape and tensor slice
    thread_slice_info.input_tensor_slices[0].clear();
    for (size_t input_idx = 0; input_idx < input_num; ++input_idx) {
      auto in_tensor_slice_info = slice_info->GetInputTensorSlice(input_idx);
      const auto &input_shape = in_tensor_slice_info->GetShapeBySliceIdx(slice_idx);
      const auto &input_shape_start = in_tensor_slice_info->GetShapeRangeStartBySliceIdx(slice_idx);
      if (input_shape_start.size() != input_shape.size()) {
        MS_LOG(WARNING) << "Input shape start size is not equal to shape size, skip set thread slice info for node["
                        << slice_nodes[slice_idx]->fullname_with_scope();
        return;
      }
      std::vector<DimRange> in_tensor_slice;
      for (size_t dim = 0; dim < input_shape.size(); ++dim) {
        (void)in_tensor_slice.emplace_back(input_shape_start[dim], input_shape_start[dim] + input_shape[dim]);
      }
      thread_slice_info.orig_input_shapes.push_back(common::AnfAlgo::GetPrevNodeOutputInferShape(node, input_idx));
      thread_slice_info.input_shapes[0].push_back(std::move(input_shape));
      thread_slice_info.input_tensor_slices[0].push_back(std::move(in_tensor_slice));
    }
    // set output shape and tensor slice
    thread_slice_info.output_tensor_slices[0].clear();
    for (size_t output_idx = 0; output_idx < output_num; ++output_idx) {
      auto out_tensor_slice_info = slice_info->GetOutputTensorSlice(output_idx);
      const auto &output_shape = out_tensor_slice_info->GetShapeBySliceIdx(slice_idx);
      const auto &output_shape_start = out_tensor_slice_info->GetShapeRangeStartBySliceIdx(slice_idx);
      if (output_shape_start.size() != output_shape.size()) {
        MS_LOG(WARNING) << "Output shape start size is not equal to shape size, skip set thread slice info for node["
                        << slice_nodes[slice_idx]->fullname_with_scope();
        return;
      }
      std::vector<DimRange> out_tensor_slice;
      for (size_t dim = 0; dim < output_shape.size(); ++dim) {
        (void)out_tensor_slice.emplace_back(output_shape_start[dim], output_shape_start[dim] + output_shape[dim]);
      }
      thread_slice_info.orig_output_shapes.push_back(common::AnfAlgo::GetOutputInferShape(node, output_idx));
      thread_slice_info.output_shapes[0].push_back(std::move(output_shape));
      thread_slice_info.output_tensor_slices[0].push_back(std::move(out_tensor_slice));
    }
    // set ThreadSliceInfo and ThreadScopeId attr
    SetThreadSliceInfoToNode(slice_nodes[slice_idx], thread_slice_info);
    common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(node_info.scope_id), slice_nodes[slice_idx]);
    slice_info->set_scope_id(node_info.scope_id);
    MS_LOG(INFO) << "Set thread slice info for node[" << slice_nodes[slice_idx]->fullname_with_scope()
                 << "] with value: " << ThreadSliceInfoDebugString(thread_slice_info);
  }
}
}  // namespace opt
}  // namespace mindspore
