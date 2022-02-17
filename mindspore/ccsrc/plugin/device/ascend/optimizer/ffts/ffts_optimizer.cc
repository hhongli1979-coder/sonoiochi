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
#include <algorithm>
#include "base/core_ops.h"
#include "utils/utils.h"
#include "utils/anf_utils.h"
#include "kernel/kernel.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "backend/common/optimizer/helper.h"
#include "plugin/device/ascend/optimizer/ffts/ffts_utils.h"

namespace mindspore {
namespace opt {
namespace {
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

void GetNodesBuildInfo(const AnfNodePtrList &nodes, std::vector<std::string> *formats,
                       std::vector<TypeId> *device_types, std::vector<std::string> *reshape_types) {
  MS_EXCEPTION_IF_NULL(formats);
  MS_EXCEPTION_IF_NULL(device_types);
  MS_EXCEPTION_IF_NULL(reshape_types);

  for (const auto &node : nodes) {
    MS_EXCEPTION_IF_NULL(node);
    auto node_with_idx = AnfAlgo::VisitKernel(node, 0);
    auto build_info = AnfAlgo::GetSelectKernelBuildInfo(node_with_idx.first);
    MS_EXCEPTION_IF_NULL(build_info);
    formats->push_back(build_info->GetOutputFormat(node_with_idx.second));
    device_types->push_back(build_info->GetOutputDeviceType(node_with_idx.second));
    reshape_types->push_back(build_info->GetOutputReshapeType(node_with_idx.second));
  }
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
  AnfAlgo::SetNodeAttr(kAttrGraphInputIdx, MakeValue(input_idx), input_node);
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

  auto real_input = AnfAlgo::VisitKernel(input_node, 0);
  if (orig_subgraph_node_map->find(input_node) != orig_subgraph_node_map->end()) {
    return orig_subgraph_node_map->at(input_node);
  } else if (orig_subgraph_node_map->find(real_input.first) != orig_subgraph_node_map->end()) {
    if (AnfAlgo::IsTupleOutput(real_input.first)) {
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
    if (AnfAlgo::HasNodeAttr(kAttrThreadScopeId, cnode)) {
      auto id = AnfAlgo::GetNodeAttr<int64_t>(cnode, kAttrThreadScopeId);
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
    if (AnfAlgo::GetOutputTensorNum(node) == 1) {
      auto use_nodes = manager->node_users()[node];
      for (auto use_node : use_nodes) {
        // Do not think of updatestate as real output,
        // Ensuring normal fusion requires eliminating the node of the updatestate
        if (AnfAlgo::CheckPrimitiveType(use_node.first, prim::kPrimUpdateState)) {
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
        if (AnfAlgo::CheckPrimitiveType(use_node.first, prim::kPrimUpdateState)) {
          auto new_updatestate = RemoveNodeFromUpdateState(orig_graph, node, use_node.first);
          (void)manager->Replace(use_node.first, new_updatestate);
          continue;
        }
        if (AnfAlgo::CheckPrimitiveType(use_node.first, prim::kPrimTupleGetItem)) {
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
  } else {
    graph_output = orig_subgraph_node_map.at(orig_outputs[0]);
  }
  sub_graph->set_output(graph_output);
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
  AnfAlgo::SetNodeAttr(kAttrThreadMode, MakeValue(uint32_t(ThreadMode::MANUAL)), ffts_node);
  AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), ffts_node);
  AnfAlgo::SetNodeAttr(kAttrFftsGraph, MakeValue(sub_graph), ffts_node);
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
  auto scope_nodes_map = GetScopeNodes(orig_graph);

  for (const auto &[scope_id, scope_nodes] : scope_nodes_map) {
    auto [sub_graph, orig_inputs, orig_outputs, orig_subgraph_node_map] =
      BuildFFTSSubGraphWithNodes(orig_graph, scope_nodes);
    auto ffts_op = CreateFFTSOp(orig_graph, sub_graph, orig_inputs, orig_outputs, orig_subgraph_node_map, scope_id);
    ReplaceWithFFTSOp(orig_graph, ffts_op, orig_outputs);
  }
}

void FFTSOptimizer::AddScopeIdForConvReluStub(const KernelGraphPtr &orig_graph) {
  uint32_t scope_id = 0;
  auto node_list = TopoSort(orig_graph->get_return());
  for (const auto &node : node_list) {
    if (!node->isa<CNode>()) {
      continue;
    }
    auto node_name = AnfAlgo::GetCNodeName(node);
    if (node_name == "ReLU" || node_name == kReluV2OpName) {
      auto cnode = node->cast<CNodePtr>();
      auto input_node = cnode->input(1);
      if (AnfAlgo::GetCNodeName(input_node) == kConv2DOpName) {
        AnfAlgo::SetNodeAttr(kAttrThreadMode, MakeValue(uint32_t(ThreadMode::MANUAL)), node);
        AnfAlgo::SetNodeAttr(kAttrThreadMode, MakeValue(uint32_t(ThreadMode::MANUAL)), input_node);
        AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), node);
        AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), input_node);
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
      AnfAlgo::SetNodeAttr(kAttrThreadMode, MakeValue(uint32_t(ThreadMode::MANUAL)), node);
      AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), node);
    }
  }
}
}  // namespace opt
}  // namespace mindspore