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
#include "plugin/device/ascend/optimizer/ffts_plus/modify/graph_modify/node_slice_pass.h"
#include <vector>
#include <set>
#include <memory>
#include <string>
#include <utility>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "frontend/optimizer/opt.h"
#include "backend/common/optimizer/helper.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/phony_node.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/shape_transform.h"

namespace mindspore {
namespace opt {
namespace {
AnfNodePtr CopyPrimValueNode(const AnfNodePtr &node) {
  auto prim = GetCNodePrimitive(node);
  auto new_prim = std::make_shared<Primitive>(*prim);
  return NewValueNode(new_prim);
}
}  // namespace

std::vector<AnfNodePtrList> NodeSlicePass::GetInputSliceNodesWithPhonySplit(const CNodePtr &node,
                                                                            const KernelGraphPtr &graph,
                                                                            size_t slice_num,
                                                                            const NodeSliceInfoPtr &slice_info) const {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  size_t input_size = node->size();
  std::vector<AnfNodePtrList> input_slice_nodes;
  for (size_t input_idx = 0; input_idx < input_size - 1; ++input_idx) {
    std::vector<AnfNodePtr> input_slices;
    auto input = node->input(input_idx + 1);
    if (input_idx < input_num) {
      // add real input
      auto input_tensor_slice = slice_info->GetInputTensorSlice(input_idx);
      size_t input_cut_num = input_tensor_slice->GetCutNum();
      if (input_cut_num == 1) {
        input_slices = std::vector<AnfNodePtr>(slice_num, input);
      } else if (input_cut_num == slice_num) {
        FFTSNodeInfo node_info;
        uint32_t scope_id = 0;
        if (knowledge_lib_->GetNodeInfo(node->fullname_with_scope(), &node_info)) {
          scope_id = node_info.scope_id;
        }
        input_slices =
          CreatePhonySplitWithGetItemList(input, {node, input_idx}, graph, input_tensor_slice, slice_num, scope_id);
      } else {
        MS_LOG(EXCEPTION) << "Slice num [" << slice_num << "] of node " << node->fullname_with_scope()
                          << " is not equal to input cut num [" << input_cut_num << "] of input " << input_idx
                          << ", which is " << input->fullname_with_scope();
      }
    } else {
      // add monad input
      input_slices = std::vector<AnfNodePtr>(slice_num, input);
    }
    input_slice_nodes.push_back(input_slices);
  }

  return input_slice_nodes;
}

void NodeSlicePass::SetAbstractAndScopeForSliceNode(const CNodePtr &orig_node, const AnfNodePtr &slice_node,
                                                    const NodeSliceInfoPtr &slice_info, size_t slice_idx) const {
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

void NodeSlicePass::KernelSelectForSliceNode(const CNodePtr &orig_node, const CNodePtr &slice_node) const {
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

void NodeSlicePass::SetPreCompileInfoForSliceNode(const CNodePtr &orig_node, const CNodePtr &slice_node) const {
  AnfAlgo::SetCoreType(slice_node, AnfAlgo::GetCoreType(orig_node));
  AnfAlgo::SetFusionType(slice_node, AnfAlgo::GetFusionType(orig_node));
}

void NodeSlicePass::SetThreadSliceInfoForSliceNodes(const CNodePtr &node, const std::vector<AnfNodePtr> &slice_nodes,
                                                    const NodeSliceInfoPtr &slice_info) const {
  FFTSNodeInfo node_info;
  if (!knowledge_lib_->GetNodeInfo(node->fullname_with_scope(), &node_info)) {
    return;
  }
  ThreadSliceInfo thread_slice_info;
  // set basic info
  thread_slice_info.thread_mode = node_info.ffts_mode;
  thread_slice_info.thread_scope_id = node_info.scope_id;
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
    thread_slice_info.orig_input_shapes.clear();
    thread_slice_info.input_shapes[0].clear();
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
    thread_slice_info.orig_output_shapes.clear();
    thread_slice_info.output_shapes[0].clear();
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
    thread_slice_info.dependencies.clear();
    if (slice_idx < node_info.dependencies.size()) {
      thread_slice_info.dependencies = {node_info.dependencies[slice_idx]};
    }
    // set ThreadSliceInfo and ThreadScopeId attr
    SetThreadSliceInfoToNode(slice_nodes[slice_idx], thread_slice_info);
    common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(node_info.scope_id), slice_nodes[slice_idx]);
    slice_info->set_scope_id(node_info.scope_id);
    MS_LOG(INFO) << "Set thread slice info for node[" << slice_nodes[slice_idx]->fullname_with_scope()
                 << "] with value: " << ThreadSliceInfoDebugString(thread_slice_info);
  }
}

void NodeSlicePass::TransferUpdateState(const CNodePtr &orig_node, const FuncGraphPtr &graph,
                                        const std::vector<AnfNodePtr> &slice_nodes) const {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(graph);
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto node_users = manager->node_users()[orig_node];
  for (const auto &node_index : node_users) {
    AnfNodePtr user_node = node_index.first;
    MS_EXCEPTION_IF_NULL(user_node);
    if (common::AnfAlgo::CheckPrimitiveType(user_node, prim::kPrimUpdateState)) {
      for (size_t i = 0; i < slice_nodes.size(); ++i) {
        if (i == 0) {
          manager->SetEdge(user_node, node_index.second, slice_nodes[i]);
        } else {
          manager->AddEdge(user_node, slice_nodes[i]);
        }
      }
    }
  }
}

AnfNodePtr NodeSlicePass::GetOutputWithPhonyConcat(const CNodePtr &node, const KernelGraphPtr &graph,
                                                   const std::vector<AnfNodePtr> &slice_nodes,
                                                   const NodeSliceInfoPtr &slice_info) const {
  if (slice_nodes.empty()) {
    return nullptr;
  }
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(node);
  if (output_num == 1) {
    auto phony_concat = CreatePhonyConcat({node, 0}, graph, slice_info, slice_nodes);
    return phony_concat;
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
  return make_tuple;
}

const BaseRef NodeSlicePass::DefinePattern() const {
  VarPtr V = std::make_shared<Var>();
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({V, Xs});
}

const AnfNodePtr NodeSlicePass::Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  if (node_slice_info_map_.count(node) == 0) {
    return nullptr;
  }
  auto &slice_info = node_slice_info_map_.at(node);
  size_t slice_num = slice_info->slice_num();
  if (slice_num == 1) {
    return nullptr;
  }
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);

  MS_LOG(INFO) << "Slice node [" << node->fullname_with_scope() << "] with slice size " << slice_num;
  std::vector<AnfNodePtrList> input_slice_nodes =
    GetInputSliceNodesWithPhonySplit(cnode, kernel_graph, slice_num, slice_info);

  std::vector<AnfNodePtr> slice_nodes;
  for (size_t slice_idx = 0; slice_idx < slice_num; ++slice_idx) {
    std::vector<AnfNodePtr> slice_node_inputs = {CopyPrimValueNode(cnode)};
    std::for_each(input_slice_nodes.begin(), input_slice_nodes.end(),
                  [slice_idx, &slice_node_inputs](const std::vector<AnfNodePtr> slice_innodes) {
                    slice_node_inputs.push_back(slice_innodes.at(slice_idx));
                  });
    auto slice_node = NewCNode(slice_node_inputs, kernel_graph);
    SetAbstractAndScopeForSliceNode(cnode, slice_node, slice_info, slice_idx);
    KernelSelectForSliceNode(cnode, slice_node->cast<CNodePtr>());
    SetPreCompileInfoForSliceNode(cnode, slice_node->cast<CNodePtr>());
    slice_nodes.push_back(slice_node);
  }
  SetThreadSliceInfoForSliceNodes(cnode, slice_nodes, slice_info);
  TransferUpdateState(cnode, kernel_graph, slice_nodes);
  slice_info->set_slice_nodes(slice_nodes);
  return GetOutputWithPhonyConcat(cnode, kernel_graph, slice_nodes, slice_info);
}
}  // namespace opt
}  // namespace mindspore
