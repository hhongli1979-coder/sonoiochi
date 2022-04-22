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

#include "plugin/device/ascend/optimizer/ffts/ffts_optimizer.h"
#include <vector>
#include <string>
#include <algorithm>
#include <nlohmann/json.hpp>
#include "mindspore/core/ops/core_ops.h"
#include "include/common/utils/utils.h"
#include "utils/anf_utils.h"
#include "utils/ms_context.h"
#include "kernel/kernel.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "backend/common/optimizer/helper.h"
#include "plugin/device/ascend/optimizer/ffts/ffts_utils.h"
#include "plugin/device/ascend/optimizer/ffts/ffts_knowledge_lib_manager.h"
#include "plugin/device/ascend/optimizer/ffts/hash_graph.h"
#include "include/common/debug/anf_ir_dump.h"

namespace mindspore {
namespace opt {
namespace {
using KernelWithIndex = std::pair<AnfNodePtr, size_t>;

AnfNodePtr CopyPrimNodeWithAttrs(const CNodePtr &node) {
  auto prim = GetCNodePrimitive(node);
  auto new_prim = std::make_shared<Primitive>(prim->name());
  new_prim->SetAttrs(prim->attrs());
  return NewValueNode(new_prim);
}

template <typename T>
bool CheckVecSame(const std::vector<T> &vec) {
  if (vec.size() == 0) {
    return true;
  }
  auto first_item = vec[0];
  return std::all_of(vec.begin(), vec.end(), [first_item](const T &item) { return item == first_item; });
}

void GetNodesBuildInfo(const AnfNodePtrList &nodes, std::vector<std::string> *formats,
                       std::vector<TypeId> *device_types, std::vector<std::string> *reshape_types) {
  MS_EXCEPTION_IF_NULL(formats);
  MS_EXCEPTION_IF_NULL(device_types);
  MS_EXCEPTION_IF_NULL(reshape_types);

  for (const auto &node : nodes) {
    MS_EXCEPTION_IF_NULL(node);
    auto node_with_idx = common::AnfAlgo::VisitKernel(node, 0);
    auto build_info = AnfAlgo::GetSelectKernelBuildInfo(node_with_idx.first);
    MS_EXCEPTION_IF_NULL(build_info);
    formats->push_back(build_info->GetOutputFormat(node_with_idx.second));
    device_types->push_back(build_info->GetOutputDeviceType(node_with_idx.second));
    reshape_types->push_back(build_info->GetOutputReshapeType(node_with_idx.second));
  }
}

void SetThreadSliceInfoForSliceNodes(const CNodePtr &node, const std::vector<AnfNodePtr> &slice_nodes,
                                     const NodeSliceInfoPtr &slice_info, const HashGraphPtr &hash_graph,
                                     const FFTSKnowledgeLibPtr &knowledge_lib, bool is_first_node) {
  FFTSNodeInfo node_info;
  size_t node_hash;
  if (hash_graph->GetNodeHashValue(node, &node_hash) && knowledge_lib->GetNodeInfo(node_hash, &node_info)) {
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
    thread_slice_info.input_shapes.emplace({});
    thread_slice_info.output_shapes.emplace({});
    thread_slice_info.input_tensor_slices.emplace({});
    thread_slice_info.output_tensor_slices.emplace({});
    for (size_t slice_idx = 0; slice_idx < slice_nodes.size(); ++slice_idx) {
      thread_slice_info.slice_id = slice_idx;
      // set input shape and tensor slice
      thread_slice_info.input_tensor_slices[0].clear();
      for (size_t input_idx = 0; input_idx < input_num; ++input_idx) {
        auto in_tensor_slice_info = slice_info->GetInputTensorSlice(input_idx);
        const auto &input_shape = in_tensor_slice_info->GetShapeBySliceIdx(slice_idx);
        const auto &input_shape_start = in_tensor_slice_info->GetShapeRangeStartBySliceIdx(slice_idx);
        std::vector<DimRange> in_tensor_slice;
        for (size_t dim = 0; dim < input_shape.size(); ++dim) {
          in_tensor_slice.emplace_back(input_shape_start.at(dim), input_shape_start.at(dim) + input_shape.at(dim));
        }
        thread_slice_info.input_shapes[0].push_back(std::move(input_shape));
        thread_slice_info.input_tensor_slices[0].push_back(std::move(in_tensor_slice));
      }
      // set output shape and tensor slice
      thread_slice_info.output_tensor_slices[0].clear();
      for (size_t output_idx = 0; output_idx < output_num; ++output_idx) {
        auto out_tensor_slice_info = slice_info->GetOutputTensorSlice(output_idx);
        const auto &output_shape = out_tensor_slice_info->GetShapeBySliceIdx(slice_idx);
        const auto &output_shape_start = out_tensor_slice_info->GetShapeRangeStartBySliceIdx(slice_idx);
        std::vector<DimRange> out_tensor_slice;
        for (size_t dim = 0; dim < output_shape.size(); ++dim) {
          out_tensor_slice.emplace_back(output_shape_start.at(dim), output_shape_start.at(dim) + output_shape.at(dim));
        }
        thread_slice_info.output_shapes[0].push_back(std::move(output_shape));
        thread_slice_info.output_tensor_slices[0].push_back(std::move(out_tensor_slice));
      }
      // set ThreadSliceInfo and ThreadScopeId attr
      SetThreadSliceInfoToNode(slice_nodes[slice_idx], thread_slice_info);
      common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(node_info.scope_id), slice_nodes[slice_idx]);
      MS_LOG(INFO) << "Set thread slice info for node[" << slice_nodes[slice_idx]->fullname_with_scope()
                   << "] with value: " << ThreadSliceInfoDebugString(thread_slice_info);
    }
  }
}

void SetAbstractAndScopeForSliceNode(const CNodePtr &orig_node, const AnfNodePtr &slice_node,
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
  std::vector<std::vector<size_t>> shapes;
  for (size_t i = 0; i < output_num; ++i) {
    types.push_back(common::AnfAlgo::GetOutputInferDataType(orig_node, i));
    shapes.push_back(slice_info->GetOutputShape(i, slice_idx));
  }
  common::AnfAlgo::SetOutputInferTypeAndShape(types, shapes, slice_node.get());
}

void SetAbstractAndScopeForPhonySplit(const AnfNodePtr &orig_node, const AnfNodePtr &phony_split, size_t output_idx,
                                      const TensorSliceInfoPtr &tensor_slice_info, size_t slice_num) {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(phony_split);
  MS_EXCEPTION_IF_NULL(tensor_slice_info);
  MS_EXCEPTION_IF_NULL(orig_node->scope());
  // set scope
  auto orig_scope_name = orig_node->scope()->name();
  auto node_name = common::AnfAlgo::GetCNodeName(orig_node);
  std::string new_scope_name = orig_scope_name + "/" + node_name + "-phonysplit";
  phony_split->set_scope(std::make_shared<Scope>(new_scope_name));
  // set abstract
  std::vector<TypeId> output_types(slice_num, common::AnfAlgo::GetOutputInferDataType(orig_node, output_idx));
  std::vector<std::vector<size_t>> output_shapes;
  for (size_t slice_idx = 0; slice_idx < slice_num; ++slice_idx) {
    output_shapes.push_back(tensor_slice_info->GetShapeBySliceIdx(slice_idx));
  }
  common::AnfAlgo::SetOutputInferTypeAndShape(output_types, output_shapes, phony_split.get());
  common::AnfAlgo::SetNodeAttr(kAttrNonTask, MakeValue(true), phony_split);
}

void SetKernelInfoForPhonySplit(const AnfNodePtr &phony_split, const AnfNodePtr &input, size_t slice_num) {
  MS_EXCEPTION_IF_NULL(phony_split);
  auto node_with_idx = common::AnfAlgo::VisitKernel(input, 0);
  auto build_info = AnfAlgo::GetSelectKernelBuildInfo(node_with_idx.first);
  MS_EXCEPTION_IF_NULL(build_info);
  auto input_format = build_info->GetOutputFormat(node_with_idx.second);
  auto input_device_type = build_info->GetOutputDeviceType(node_with_idx.second);
  auto input_reshape_type = build_info->GetOutputReshapeType(node_with_idx.second);
  // set kernel info
  auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
  builder->SetInputsFormat({input_format});
  builder->SetInputsDeviceType({input_device_type});
  builder->SetInputsReshapeType({input_reshape_type});
  builder->SetOutputsFormat(std::vector<std::string>(slice_num, input_format));
  builder->SetOutputsDeviceType(std::vector<TypeId>(slice_num, input_device_type));
  builder->SetOutputsReshapeType(std::vector<std::string>(slice_num, input_reshape_type));
  AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), phony_split.get());
}

void SetAbstractAndScopeForPhonyConcat(const AnfNodePtr &orig_node, const AnfNodePtr &phony_concat, size_t output_idx) {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(phony_concat);
  MS_EXCEPTION_IF_NULL(orig_node->scope());
  // set scope
  auto orig_scope_name = orig_node->scope()->name();
  auto node_name = common::AnfAlgo::GetCNodeName(orig_node);
  std::string new_scope_name = orig_scope_name + "/" + node_name + "-phonyconcat";
  phony_concat->set_scope(std::make_shared<Scope>(new_scope_name));
  // set abstract
  common::AnfAlgo::SetOutputInferTypeAndShape({common::AnfAlgo::GetOutputInferDataType(orig_node, output_idx)},
                                              {common::AnfAlgo::GetOutputInferShape(orig_node, output_idx)},
                                              phony_concat.get());
  common::AnfAlgo::SetNodeAttr(kAttrNonTask, MakeValue(true), phony_concat);
}

void SetKernelInfoForPhonyConcat(const AnfNodePtr &phony_concat, const std::vector<AnfNodePtr> &inputs) {
  MS_EXCEPTION_IF_NULL(phony_concat);
  std::vector<std::string> inputs_format;
  std::vector<TypeId> inputs_device_type;
  std::vector<std::string> inputs_reshape_type;
  GetNodesBuildInfo(inputs, &inputs_format, &inputs_device_type, &inputs_reshape_type);
  // check input
  if (!CheckVecSame(inputs_format) || !CheckVecSame(inputs_device_type) || !CheckVecSame(inputs_reshape_type)) {
    MS_LOG(EXCEPTION) << "The input kernel infos of PhonyConcat node[" << phony_concat->fullname_with_scope()
                      << "] is not same, with input formats are " << inputs_format << ", input device types are "
                      << inputs_device_type << ", input reshape types are " << inputs_reshape_type;
  }
  // set kernel info
  auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
  builder->SetInputsFormat(inputs_format);
  builder->SetInputsDeviceType(inputs_device_type);
  builder->SetInputsReshapeType(inputs_reshape_type);
  builder->SetOutputsFormat({inputs_format[0]});
  builder->SetOutputsDeviceType({inputs_device_type[0]});
  builder->SetOutputsReshapeType({inputs_reshape_type[0]});
  AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), phony_concat.get());
}

AnfNodePtr RemoveNodeFromUpdateState(const FuncGraphPtr &graph, const AnfNodePtr &node, const AnfNodePtr &updatestate) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(updatestate);
  auto updatestate_cnode = updatestate->cast<CNodePtr>();
  auto inputs = updatestate_cnode->inputs();
  std::vector<AnfNodePtr> new_inputs;
  (void)std::copy_if(inputs.begin(), inputs.end(), std::back_inserter(new_inputs),
                     [node](const AnfNodePtr &input) { return node != input; });
  auto new_updatestate = graph->NewCNode(new_inputs);
  MS_EXCEPTION_IF_NULL(new_updatestate);
  new_updatestate->set_scope(updatestate->scope());
  new_updatestate->set_abstract(updatestate->abstract());
  return new_updatestate;
}

void SetKernelBuildInfoForNode(const AnfNodePtr &node, const AnfNodePtrList &orig_inputs,
                               const AnfNodePtrList &orig_outputs) {
  MS_EXCEPTION_IF_NULL(node);
  // get inputs build info
  std::vector<std::string> inputs_format;
  std::vector<TypeId> inputs_device_type;
  std::vector<std::string> inputs_reshape_type;
  GetNodesBuildInfo(orig_inputs, &inputs_format, &inputs_device_type, &inputs_reshape_type);
  // get outputs build info
  std::vector<std::string> outputs_format;
  std::vector<TypeId> outputs_device_type;
  std::vector<std::string> outputs_reshape_type;
  GetNodesBuildInfo(orig_outputs, &outputs_format, &outputs_device_type, &outputs_reshape_type);

  // set build info
  auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
  builder->SetInputsFormat(inputs_format);
  builder->SetInputsDeviceType(inputs_device_type);
  builder->SetInputsReshapeType(inputs_reshape_type);
  builder->SetOutputsFormat(outputs_format);
  builder->SetOutputsDeviceType(outputs_device_type);
  builder->SetOutputsReshapeType(outputs_reshape_type);
  builder->SetKernelType(KernelType::FFTS_PLUS_KERNEL);
  AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), node.get());
}

AnfNodePtr CreateSubGraphInputNode(const KernelGraphPtr &sub_graph, const AnfNodePtr &orig_node, size_t input_idx) {
  auto input_node = sub_graph->NewCNode({NewValueNode(std::make_shared<Primitive>(kSubGraphInputOpName))});
  MS_EXCEPTION_IF_NULL(input_node);
  input_node->set_abstract(orig_node->abstract());
  common::AnfAlgo::SetNodeAttr(kAttrGraphInputIdx, MakeValue(input_idx), input_node);
  return input_node;
}

AnfNodePtr RefSubGraphNodeInput(const AnfNodePtr &input_node, const KernelGraphPtr &sub_graph,
                                HashMap<AnfNodePtr, AnfNodePtr> *orig_subgraph_node_map, AnfNodePtrList *orig_inputs) {
  MS_EXCEPTION_IF_NULL(input_node);
  MS_EXCEPTION_IF_NULL(sub_graph);
  MS_EXCEPTION_IF_NULL(orig_subgraph_node_map);
  MS_EXCEPTION_IF_NULL(orig_inputs);
  if (HasAbstractMonad(input_node)) {
    return nullptr;
  }

  auto real_input = common::AnfAlgo::VisitKernel(input_node, 0);
  if (orig_subgraph_node_map->find(input_node) != orig_subgraph_node_map->end()) {
    return orig_subgraph_node_map->at(input_node);
  } else if (orig_subgraph_node_map->find(real_input.first) != orig_subgraph_node_map->end()) {
    if (common::AnfAlgo::IsTupleOutput(real_input.first)) {
      (*orig_subgraph_node_map)[input_node] =
        CreatTupleGetItemNode(sub_graph, (*orig_subgraph_node_map)[real_input.first], real_input.second);
    } else {
      (*orig_subgraph_node_map)[input_node] = real_input.first;
    }
    return orig_subgraph_node_map->at(input_node);
  }

  if (input_node->isa<ValueNode>() || input_node->isa<Parameter>()) {
    (*orig_subgraph_node_map)[input_node] = input_node;
  } else if (orig_subgraph_node_map->find(input_node) == orig_subgraph_node_map->end()) {
    (*orig_subgraph_node_map)[input_node] = CreateSubGraphInputNode(sub_graph, input_node, orig_inputs->size());
    orig_inputs->push_back(input_node);
  }
  return orig_subgraph_node_map->at(input_node);
}
}  // namespace

void FFTSOptimizer::PreProcess(const KernelGraphPtr &graph){};

void GetShapeSlice(const std::vector<size_t> &shape, size_t axis, size_t cut_value, ShapeSliceInfo *shape_slice) {
  if (axis >= shape.size()) {
    MS_LOG(EXCEPTION) << "Index out of range, shape is " << shape.size() << "-D, but got index " << axis;
  }
  if (cut_value == 0 || shape[axis] < cut_value) {
    MS_LOG(EXCEPTION) << "Cut length error, shape dim is " << shape[axis] << ", but got cut length " << cut_value;
  }
  shape_slice->idx = 0;
  for (size_t i = 0; i < shape.size(); ++i) {
    shape_slice->shape_range[i] = std::vector<DimRange>{};
  }

  std::vector<DimRange> cut_range;
  size_t base_size = shape[axis] / cut_value;
  size_t len = shape[axis] % cut_value;
  size_t begin_index = 0;
  for (size_t dim = 0; dim < shape.size(); ++dim) {
    if (dim == axis) {
      for (size_t cut_idx = 0; cut_idx < cut_value; ++cut_idx) {
        size_t cut_size = cut_idx < len ? base_size + 1 : base_size;
        (void)shape_slice->shape_range[dim].emplace_back(begin_index, begin_index + cut_size);
        begin_index += cut_size;
      }
    } else {
      (void)shape_slice->shape_range[dim].emplace_back(0, shape[dim]);
    }
  }
}

std::pair<std::vector<ShapeSliceInfo>, std::vector<ShapeSliceInfo>> InferNodeShapeStub(const CNodePtr &node,
                                                                                       size_t axis, size_t cut_value) {
  auto input_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);
  ShapeSliceInfo input_shape_slice;
  GetShapeSlice(input_shape, axis, cut_value, &input_shape_slice);

  auto output_shape = common::AnfAlgo::GetOutputInferShape(node, 0);
  ShapeSliceInfo output_shape_slice;
  GetShapeSlice(output_shape, axis, cut_value, &output_shape_slice);

  return {std::vector<ShapeSliceInfo>{input_shape_slice}, std::vector<ShapeSliceInfo>{output_shape_slice}};
}

void FFTSOptimizer::InferShapeForFFTSStub(const KernelGraphPtr &graph, const HashGraphPtr &hash_graph,
                                          const FFTSKnowledgeLibPtr &knowledge_lib) {
  auto nodes = TopoSort(graph->get_return());
  // slice all real cnode
  for (auto &node : nodes) {
    size_t node_hash;
    FFTSNodeInfo node_info;
    if (AnfUtils::IsRealCNodeKernel(node) && hash_graph->GetNodeHashValue(node, &node_hash) &&
        knowledge_lib->GetNodeInfo(node_hash, &node_info)) {
      auto cnode = node->cast<CNodePtr>();
      auto node_slice_info = std::make_shared<NodeSliceInfo>(cnode);
      const auto &[input_shape_slices, output_shape_slices] =
        InferNodeShapeStub(cnode, node_info.cut_type[0], node_info.cut_value[0]);
      node_slice_info->set_scope_id(node_info.scope_id);
      node_slice_info->UpdateInputTensorSlices(input_shape_slices, node_info.cut_value[0]);
      node_slice_info->UpdateOutputTensorSlices(output_shape_slices, node_info.cut_value[0]);
      node_slice_info_map_.emplace(node, node_slice_info);
    }
  }
}

AnfNodePtr CreatePhonyConcat(const KernelWithIndex &real_input, const KernelGraphPtr &graph,
                             const NodeSliceInfoPtr &innode_slice_info, const AnfNodePtrList &innode_slice_nodes) {
  // create phony concat
  std::vector<AnfNodePtr> concat_inputs = {NewValueNode(std::make_shared<Primitive>(kPhonyConcatOpName))};
  std::copy(innode_slice_nodes.begin(), innode_slice_nodes.end(), std::back_inserter(concat_inputs));
  auto phony_concat = graph->NewCNode(concat_inputs);
  MS_EXCEPTION_IF_NULL(phony_concat);
  SetAbstractAndScopeForPhonyConcat(real_input.first, phony_concat, real_input.second);
  SetKernelInfoForPhonyConcat(phony_concat, innode_slice_nodes);
  innode_slice_info->SetPhonyConcat(phony_concat, real_input.second);
  // set is_last_node in ThreadSliceInfo
  std::for_each(innode_slice_nodes.begin(), innode_slice_nodes.end(), [](const AnfNodePtr &node) {
    ThreadSliceInfo thread_slice_info;
    if (GetThreadSliceInfoFromNode(node, &thread_slice_info)) {
      thread_slice_info.is_last_node = true;
      SetThreadSliceInfoToNode(node, thread_slice_info);
    }
  });
  common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(innode_slice_info->scope_id()), phony_concat);
  return phony_concat;
}

AnfNodePtrList CreatePhonySplitWithGetItemList(const KernelWithIndex &real_input, const AnfNodePtr &input,
                                               const KernelGraphPtr &graph, const TensorSliceInfoPtr &tensor_slice_info,
                                               size_t slice_num, uint32_t scope_id) {
  std::vector<AnfNodePtr> split_inputs = {NewValueNode(std::make_shared<Primitive>(kPhonySplitOpName)), input};
  auto phony_split = graph->NewCNode(split_inputs);
  MS_EXCEPTION_IF_NULL(phony_split);
  SetAbstractAndScopeForPhonySplit(real_input.first, phony_split, real_input.second, tensor_slice_info, slice_num);
  SetKernelInfoForPhonySplit(phony_split, input, slice_num);
  common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), phony_split);
  AnfNodePtrList get_item_list;
  CreateMultipleOutputsOfAnfNode(graph, phony_split, slice_num, &get_item_list);
  return get_item_list;
}

bool FFTSOptimizer::GetInputSliceNodes(const CNodePtr &node, const KernelGraphPtr &graph, size_t slice_num,
                                       const NodeSliceInfoPtr &slice_info,
                                       std::vector<AnfNodePtrList> *input_slice_nodes) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  bool is_first_node = false;
  for (size_t input_idx = 0; input_idx < input_num; ++input_idx) {
    auto real_input = common::AnfAlgo::VisitKernel(node->input(input_idx + 1), 0);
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
        auto get_item_list = CreatePhonySplitWithGetItemList(real_input, innode_slice_nodes[0], graph,
                                                             input_tensor_slice, slice_num, slice_info->scope_id());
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

void FFTSOptimizer::KernelSelectForSliceNode(const CNodePtr &orig_node, const CNodePtr &slice_node) {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(slice_node);
  kernel_select_->SelectKernel(slice_node);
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

void FFTSOptimizer::SliceNode(const CNodePtr &node, const KernelGraphPtr &graph, const HashGraphPtr &hash_graph,
                              const FFTSKnowledgeLibPtr &knowledge_lib) {
  MS_EXCEPTION_IF_NULL(node);
  auto slice_info = node_slice_info_map_.at(node);
  size_t slice_num = slice_info->slice_num();
  std::vector<AnfNodePtrList> input_slice_nodes;
  bool is_first_node = GetInputSliceNodes(node, graph, slice_num, slice_info, &input_slice_nodes);

  std::vector<AnfNodePtr> slice_nodes;
  if (slice_num == 1) {
    // not sliced, just replace input
    for (size_t input_idx = 0; input_idx < input_slice_nodes.size(); ++input_idx) {
      auto manager = graph->manager();
      MS_EXCEPTION_IF_NULL(manager);
      manager->SetEdge(node, input_idx + 1, input_slice_nodes[input_idx].at(0));
    }
    slice_nodes.push_back(node);
  } else {
    MS_LOG(INFO) << "Slice node[" << node->fullname_with_scope() << "] with slice size " << slice_num;
    for (size_t slice_idx = 0; slice_idx < slice_num; ++slice_idx) {
      std::vector<AnfNodePtr> slice_node_inputs = {CopyPrimNodeWithAttrs(node)};
      std::for_each(input_slice_nodes.begin(), input_slice_nodes.end(),
                    [slice_idx, &slice_node_inputs](const std::vector<AnfNodePtr> slice_innodes) {
                      slice_node_inputs.push_back(slice_innodes.at(slice_idx));
                    });
      auto slice_node = NewCNode(slice_node_inputs, graph, {node});
      SetAbstractAndScopeForSliceNode(node, slice_node, slice_info, slice_idx);
      KernelSelectForSliceNode(node, slice_node->cast<CNodePtr>());
      slice_nodes.push_back(slice_node);
    }
    SetThreadSliceInfoForSliceNodes(node, slice_nodes, slice_info, hash_graph, knowledge_lib, is_first_node);
  }
  slice_info->SetSliceNodes(slice_nodes);
}

void FFTSOptimizer::SliceGraphNodes(const KernelGraphPtr &graph, const HashGraphPtr &hash_graph,
                                    const FFTSKnowledgeLibPtr &knowledge_lib) {
  auto nodes = TopoSort(graph->get_return());
  // slice all real cnode
  for (auto &node : nodes) {
    MS_EXCEPTION_IF_NULL(node);
    if (AnfUtils::IsRealCNodeKernel(node)) {
      auto cnode = node->cast<CNodePtr>();
      if (node_slice_info_map_.count(cnode) == 0) {
        node_slice_info_map_.emplace(cnode, std::make_shared<NodeSliceInfo>(cnode));
      }
      SliceNode(cnode, graph, hash_graph, knowledge_lib);
    }
  }
}

void FFTSOptimizer::GenarateGraphTiling(const KernelGraphPtr &graph, const HashGraphPtr &hash_graph,
                                        const FFTSKnowledgeLibPtr &knowledge_lib) {
  InferShapeForFFTSStub(graph, hash_graph, knowledge_lib);
  SliceGraphNodes(graph, hash_graph, knowledge_lib);
};

void FFTSOptimizer::StaticOptimize(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "FFTS StaticOptimize start for graph " << std::to_string(graph->graph_id());
  auto hash_graph = std::make_shared<HashGraph>(graph);
  hash_graph->DebugHashValue();
  FFTSKnowledgeLibPtr ffts_knowledge_lib;
  if (FFTSKnowledgeLibManager::Instance().Query(hash_graph->Hash(), &ffts_knowledge_lib)) {
    MS_LOG(INFO) << "Query FFTS knowledge lib succeed, graph name: " << ffts_knowledge_lib->graph_name()
                 << ", hash id: " << ffts_knowledge_lib->graph_id();
    PreProcess(graph);
    GenarateGraphTiling(graph, hash_graph, ffts_knowledge_lib);
  }
  MS_LOG(INFO) << "FFTS StaticOptimize end for graph " << std::to_string(graph->graph_id());

#ifdef ENABLE_DUMP_IR
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  bool save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  if (save_graphs) {
    std::string file_name = "hwopt_d_ffts_after_static_optimize_graph_" + std::to_string(graph->graph_id()) + ".ir";
    DumpIR(file_name, graph, true);
  }
#endif
}

mindspore::HashMap<int64_t, AnfNodePtrList> FFTSOptimizer::GetScopeNodes(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  mindspore::HashMap<int64_t, AnfNodePtrList> scope_nodes;
  auto nodes = TopoSort(graph->get_return());
  for (auto &node : nodes) {
    MS_EXCEPTION_IF_NULL(node);
    if (!AnfUtils::IsRealCNodeKernel(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (common::AnfAlgo::HasNodeAttr(kAttrThreadScopeId, cnode)) {
      auto id = common::AnfAlgo::GetNodeAttr<uint32_t>(cnode, kAttrThreadScopeId);
      scope_nodes[id].push_back(cnode);
    }
  }

  return scope_nodes;
}

AnfNodePtrList FFTSOptimizer::BuildSubGraphNodesWithOrigInputListReturn(
  const AnfNodePtrList &scope_nodes, const KernelGraphPtr &sub_graph,
  HashMap<AnfNodePtr, AnfNodePtr> *orig_subgraph_node_map) {
  MS_EXCEPTION_IF_NULL(sub_graph);
  AnfNodePtrList orig_inputs;
  for (size_t node_idx = 0; node_idx < scope_nodes.size(); ++node_idx) {
    const auto &node = scope_nodes[node_idx];
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    std::vector<AnfNodePtr> new_node_inputs{cnode->input(0)};
    for (size_t idx = 1; idx < cnode->inputs().size(); ++idx) {
      auto input_node = cnode->input(idx);
      auto new_input = RefSubGraphNodeInput(input_node, sub_graph, orig_subgraph_node_map, &orig_inputs);
      if (new_input != nullptr) {
        new_node_inputs.push_back(new_input);
      }
    }
    (*orig_subgraph_node_map)[node] = NewCNode(new_node_inputs, sub_graph, {node});
    (*orig_subgraph_node_map)[node]->set_abstract(node->abstract());
    (*orig_subgraph_node_map)[node]->set_scope(node->scope());
    (*orig_subgraph_node_map)[node]->set_kernel_info(node->kernel_info_ptr());
  }

  AnfNodePtrList subgraph_inputs;
  std::transform(orig_inputs.begin(), orig_inputs.end(), std::back_inserter(subgraph_inputs),
                 [orig_subgraph_node_map](AnfNodePtr node) { return orig_subgraph_node_map->at(node); });
  sub_graph->SetGraphInputs(subgraph_inputs);

  return orig_inputs;
}

AnfNodePtrList FFTSOptimizer::GetScopeNodesOrigOutputList(const KernelGraphPtr &orig_graph,
                                                          const AnfNodePtrList &scope_nodes) {
  MS_EXCEPTION_IF_NULL(orig_graph);
  auto manager = orig_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  AnfNodePtrList orig_outputs;
  for (size_t node_idx = 0; node_idx < scope_nodes.size(); ++node_idx) {
    const auto &node = scope_nodes[node_idx];
    if (common::AnfAlgo::GetOutputTensorNum(node) == 1) {
      auto use_nodes = manager->node_users()[node];
      for (auto use_node : use_nodes) {
        // Do not think of updatestate as real output,
        // Ensuring normal fusion requires eliminating the node of the updatestate
        if (common::AnfAlgo::CheckPrimitiveType(use_node.first, prim::kPrimUpdateState)) {
          auto new_updatestate = RemoveNodeFromUpdateState(orig_graph, node, use_node.first);
          (void)manager->Replace(use_node.first, new_updatestate);
          continue;
        }
        if (std::find(scope_nodes.begin(), scope_nodes.end(), use_node.first) == scope_nodes.end()) {
          orig_outputs.push_back(node);
          break;
        }
      }
    } else {
      // for multi-output node, add every output into list with getitem
      std::vector<AnfNodePtr> output_getitem_nodes;
      auto use_nodes = manager->node_users()[node];
      for (auto &use_node : use_nodes) {
        if (common::AnfAlgo::CheckPrimitiveType(use_node.first, prim::kPrimUpdateState)) {
          auto new_updatestate = RemoveNodeFromUpdateState(orig_graph, node, use_node.first);
          (void)manager->Replace(use_node.first, new_updatestate);
          continue;
        }
        if (common::AnfAlgo::CheckPrimitiveType(use_node.first, prim::kPrimTupleGetItem)) {
          (void)output_getitem_nodes.emplace_back(use_node.first);
        }
      }
      std::sort(output_getitem_nodes.begin(), output_getitem_nodes.end(), CompareTupleGetitem);
      for (auto &getitem : output_getitem_nodes) {
        MS_EXCEPTION_IF_NULL(getitem);
        for (auto &item_use_node : manager->node_users()[getitem]) {
          if (std::find(scope_nodes.begin(), scope_nodes.end(), item_use_node.first) == scope_nodes.end()) {
            orig_outputs.push_back(getitem);
            break;
          }
        }
      }
    }
  }

  return orig_outputs;
}

std::tuple<KernelGraphPtr, AnfNodePtrList, AnfNodePtrList, HashMap<AnfNodePtr, AnfNodePtr>>
FFTSOptimizer::BuildFFTSSubGraphWithNodes(const KernelGraphPtr &orig_graph, const AnfNodePtrList &scope_nodes) {
  MS_EXCEPTION_IF_NULL(orig_graph);
  auto sub_graph = std::make_shared<session::KernelGraph>();
  HashMap<AnfNodePtr, AnfNodePtr> orig_subgraph_node_map;
  auto orig_inputs = BuildSubGraphNodesWithOrigInputListReturn(scope_nodes, sub_graph, &orig_subgraph_node_map);
  auto orig_outputs = GetScopeNodesOrigOutputList(orig_graph, scope_nodes);

  AnfNodePtr graph_output;
  if (orig_outputs.size() > 1) {
    // insert make_tuple for graph output when output size > 1
    AnfNodePtrList tuple_input_list;
    std::transform(
      std::begin(orig_outputs), std::end(orig_outputs), std::back_inserter(tuple_input_list),
      [&orig_subgraph_node_map](const AnfNodePtr &orig) -> AnfNodePtr { return orig_subgraph_node_map.at(orig); });
    graph_output = CreateMakeTupleNode(sub_graph, tuple_input_list);
  } else if (orig_outputs.size() == 1) {
    graph_output = orig_subgraph_node_map.at(orig_outputs[0]);
  } else {
    MS_LOG(EXCEPTION) << "Graph output size should not be 0.";
  }
  sub_graph->set_output(graph_output);
  auto manager = orig_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  manager->AddFuncGraph(sub_graph);
  return {sub_graph, orig_inputs, orig_outputs, orig_subgraph_node_map};
}

AnfNodePtr FFTSOptimizer::CreateFFTSOp(const FuncGraphPtr &orig_graph, const FuncGraphPtr &sub_graph,
                                       const AnfNodePtrList &orig_inputs, const AnfNodePtrList &orig_outputs,
                                       const HashMap<AnfNodePtr, AnfNodePtr> &orig_subgraph_node_map,
                                       uint32_t scope_id) {
  std::vector<AnfNodePtr> ffts_inputs{NewValueNode(std::make_shared<Primitive>(kFFTSOpName))};
  ffts_inputs.insert(ffts_inputs.end(), orig_inputs.begin(), orig_inputs.end());
  auto ffts_node = orig_graph->NewCNode(ffts_inputs);
  MS_EXCEPTION_IF_NULL(ffts_node);
  ffts_node->set_abstract(sub_graph->output()->abstract());
  common::AnfAlgo::SetNodeAttr(kAttrThreadMode, MakeValue(uint32_t(ThreadMode::MANUAL)), ffts_node);
  common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), ffts_node);
  common::AnfAlgo::SetNodeAttr(kAttrFftsGraph, MakeValue(sub_graph), ffts_node);
  SetKernelBuildInfoForNode(ffts_node, orig_inputs, orig_outputs);
  return ffts_node;
}

void FFTSOptimizer::ReplaceWithFFTSOp(const FuncGraphPtr &orig_graph, const AnfNodePtr &ffts_op,
                                      const AnfNodePtrList &orig_outputs) {
  MS_EXCEPTION_IF_NULL(orig_graph);
  auto manager = orig_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  // single output
  if (orig_outputs.size() == 1) {
    (void)manager->Replace(orig_outputs[0], ffts_op);
    return;
  }
  // multi output
  for (size_t out_idx = 0; out_idx < orig_outputs.size(); out_idx++) {
    auto getitem = CreatTupleGetItemNode(orig_graph, ffts_op, out_idx);
    (void)manager->Replace(orig_outputs[out_idx], getitem);
  }
}

void FFTSOptimizer::TransSubGraphToFFTSOp(const KernelGraphPtr &orig_graph) {
  MS_LOG(INFO) << "FFTS TransSubGraphToFFTSOp start for graph " << std::to_string(orig_graph->graph_id());
  auto scope_nodes_map = GetScopeNodes(orig_graph);

  for (const auto &[scope_id, scope_nodes] : scope_nodes_map) {
    auto [sub_graph, orig_inputs, orig_outputs, orig_subgraph_node_map] =
      BuildFFTSSubGraphWithNodes(orig_graph, scope_nodes);
    auto ffts_op = CreateFFTSOp(orig_graph, sub_graph, orig_inputs, orig_outputs, orig_subgraph_node_map, scope_id);
    ReplaceWithFFTSOp(orig_graph, ffts_op, orig_outputs);
  }
  MS_LOG(INFO) << "FFTS TransSubGraphToFFTSOp end for graph " << std::to_string(orig_graph->graph_id());
}

void FFTSOptimizer::AddScopeIdForConvReluStub(const KernelGraphPtr &orig_graph) {
  uint32_t scope_id = 0;
  auto node_list = TopoSort(orig_graph->get_return());
  for (const auto &node : node_list) {
    if (!node->isa<CNode>()) {
      continue;
    }
    auto node_name = common::AnfAlgo::GetCNodeName(node);
    if (node_name == "ReLU" || node_name == kReluV2OpName) {
      auto cnode = node->cast<CNodePtr>();
      auto input_node = cnode->input(1);
      if (common::AnfAlgo::GetCNodeName(input_node) == kConv2DOpName) {
        common::AnfAlgo::SetNodeAttr(kAttrThreadMode, MakeValue(uint32_t(ThreadMode::MANUAL)), node);
        common::AnfAlgo::SetNodeAttr(kAttrThreadMode, MakeValue(uint32_t(ThreadMode::MANUAL)), input_node);
        common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), node);
        common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), input_node);
        ++scope_id;
      }
    }
  }
}

void FFTSOptimizer::AddScopeIdForAllStub(const KernelGraphPtr &orig_graph) {
  uint32_t scope_id = 0;
  auto node_list = TopoSort(orig_graph->get_return());
  for (const auto &node : node_list) {
    if (AnfUtils::IsRealCNodeKernel(node) && !IsPrimitiveCNode(node, prim::kPrimReturn)) {
      common::AnfAlgo::SetNodeAttr(kAttrThreadMode, MakeValue(uint32_t(ThreadMode::MANUAL)), node);
      common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), node);
    }
  }
}
}  // namespace opt
}  // namespace mindspore
