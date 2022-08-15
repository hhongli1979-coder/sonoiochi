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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/ffts_node/ffts_node_modify.h"
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include "ir/graph_utils.h"
#include "utils/anf_utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/optimizer/helper.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "kernel/kernel_build_info.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"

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
}  // namespace

AnfNodePtr FFTSNodeModify::CreateSubGraphInputNode(const KernelGraphPtr &sub_graph, const AnfNodePtr &orig_node,
                                                   size_t input_idx) {
  auto input_node = sub_graph->NewCNode({NewValueNode(std::make_shared<Primitive>(kSubGraphInputOpName))});
  MS_EXCEPTION_IF_NULL(input_node);
  input_node->set_abstract(orig_node->abstract());
  common::AnfAlgo::SetNodeAttr(kAttrGraphInputIdx, MakeValue(input_idx), input_node);
  return input_node;
}

AnfNodePtr FFTSNodeModify::RefSubGraphNodeInput(const AnfNodePtr &input_node, const KernelGraphPtr &sub_graph,
                                                AnfNodePtrList *orig_inputs) {
  MS_EXCEPTION_IF_NULL(input_node);
  MS_EXCEPTION_IF_NULL(sub_graph);
  MS_EXCEPTION_IF_NULL(orig_inputs);

  // TODO(ycj): Don't skip monad node.
  if (HasAbstractMonad(input_node)) {
    return nullptr;
  }

  auto real_input = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0);
  if (subgraph_node_representation_.find(input_node) != subgraph_node_representation_.end()) {
    return subgraph_node_representation_.at(input_node);
  } else if (subgraph_node_representation_.find(real_input.first) != subgraph_node_representation_.end()) {
    if (common::AnfAlgo::IsTupleOutput(real_input.first)) {
      subgraph_node_representation_[input_node] =
        CreatTupleGetItemNode(sub_graph, subgraph_node_representation_[real_input.first], real_input.second);
    } else {
      subgraph_node_representation_[input_node] = subgraph_node_representation_[real_input.first];
    }
    return subgraph_node_representation_.at(input_node);
  }

  if (input_node->isa<ValueNode>() || input_node->isa<Parameter>()) {
    subgraph_node_representation_[input_node] = input_node;
  }
  subgraph_node_representation_[input_node] = CreateSubGraphInputNode(sub_graph, input_node, orig_inputs->size());
  orig_inputs->push_back(input_node);
  return subgraph_node_representation_.at(input_node);
}

AnfNodePtrList FFTSNodeModify::CreateSubGraphInputListAndNodeList(const KernelGraphPtr &sub_graph) {
  MS_EXCEPTION_IF_NULL(sub_graph);
  AnfNodePtrList orig_inputs;
  for (size_t node_idx = 0; node_idx < scope_nodes_.size(); ++node_idx) {
    const auto &node = scope_nodes_[node_idx];
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    std::vector<AnfNodePtr> new_node_inputs{cnode->input(0)};
    for (size_t idx = 1; idx < cnode->inputs().size(); ++idx) {
      auto input_node = cnode->input(idx);
      auto new_input = RefSubGraphNodeInput(input_node, sub_graph, &orig_inputs);
      if (new_input != nullptr) {
        new_node_inputs.push_back(new_input);
      }
    }
    auto new_cnode = NewCNode(new_node_inputs, sub_graph, {node});
    new_cnode->set_abstract(node->abstract());
    new_cnode->set_scope(node->scope());
    new_cnode->set_kernel_info(node->kernel_info_ptr());
    subgraph_node_representation_.emplace(node, new_cnode);
  }

  AnfNodePtrList subgraph_inputs;
  std::transform(orig_inputs.begin(), orig_inputs.end(), std::back_inserter(subgraph_inputs),
                 [this](AnfNodePtr node) { return subgraph_node_representation_.at(node); });
  sub_graph->SetGraphInputs(subgraph_inputs);
  return orig_inputs;
}

AnfNodePtrList FFTSNodeModify::GetSubGraphOutputList(const KernelGraphPtr &graph, const KernelGraphPtr &sub_graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  AnfNodePtrList orig_outputs;
  for (size_t node_idx = 0; node_idx < scope_nodes_.size(); ++node_idx) {
    const auto &node = scope_nodes_[node_idx];
    if (common::AnfAlgo::GetOutputTensorNum(node) == 1) {
      auto use_nodes = manager->node_users()[node];
      for (auto use_node : use_nodes) {
        // Do not think of updatestate as real output,
        // Ensuring normal fusion requires eliminating the node of the updatestate
        // TODO(ycj): keep updatestate?
        if (common::AnfAlgo::CheckPrimitiveType(use_node.first, prim::kPrimUpdateState)) {
          auto new_updatestate = RemoveNodeFromUpdateState(graph, node, use_node.first);
          (void)manager->Replace(use_node.first, new_updatestate);
          continue;
        }
        if (std::find(scope_nodes_.begin(), scope_nodes_.end(), use_node.first) == scope_nodes_.end()) {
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
          auto new_updatestate = RemoveNodeFromUpdateState(graph, node, use_node.first);
          (void)manager->Replace(use_node.first, new_updatestate);
          continue;
        }
        if (common::AnfAlgo::CheckPrimitiveType(use_node.first, prim::kPrimTupleGetItem)) {
          (void)output_getitem_nodes.emplace_back(use_node.first);
        }
      }
      std::sort(output_getitem_nodes.begin(), output_getitem_nodes.end(), CompareTupleGetitem);
      for (const auto &getitem : output_getitem_nodes) {
        MS_EXCEPTION_IF_NULL(getitem);
        for (auto &item_use_node : manager->node_users()[getitem]) {
          if (std::find(scope_nodes_.begin(), scope_nodes_.end(), item_use_node.first) == scope_nodes_.end()) {
            orig_outputs.push_back(getitem);
            if (subgraph_node_representation_.find(getitem) == subgraph_node_representation_.end()) {
              // some getitem of output is not traversed in CreateInput
              if (subgraph_node_representation_.find(node) == subgraph_node_representation_.end()) {
                MS_LOG(EXCEPTION) << "Cannot find subgraph representation for node " << node->fullname_with_scope();
              }
              auto new_getitem = CreatTupleGetItemNode(sub_graph, subgraph_node_representation_[node],
                                                       SizeToLong(GetGetitemIndex(getitem)));
              subgraph_node_representation_[getitem] = new_getitem;
            }
            break;
          }
        }
      }
    }
  }

  return orig_outputs;
}

std::tuple<KernelGraphPtr, AnfNodePtrList, AnfNodePtrList> FFTSNodeModify::BuildFFTSSubGraphWithNodes(
  const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto sub_graph = std::make_shared<session::KernelGraph>();
  auto orig_inputs = CreateSubGraphInputListAndNodeList(sub_graph);
  auto orig_outputs = GetSubGraphOutputList(graph, sub_graph);

  AnfNodePtr graph_output;
  for (const auto &orig_output : orig_outputs) {
    if (subgraph_node_representation_.find(orig_output) == subgraph_node_representation_.end()) {
      MS_LOG(EXCEPTION) << "Can not find represent node for orig output " << orig_output->fullname_with_scope();
    }
  }
  if (orig_outputs.size() > 1) {
    // insert make_tuple for graph output when output size > 1
    AnfNodePtrList tuple_input_list;
    std::transform(std::begin(orig_outputs), std::end(orig_outputs), std::back_inserter(tuple_input_list),
                   [this](const AnfNodePtr &orig) -> AnfNodePtr { return subgraph_node_representation_[orig]; });
    graph_output = CreateMakeTupleNode(sub_graph, tuple_input_list);
  } else if (orig_outputs.size() == 1) {
    graph_output = subgraph_node_representation_[orig_outputs[0]];
  } else {
    MS_LOG(EXCEPTION) << "Graph output size should not be 0.";
  }
  sub_graph->set_output(graph_output);
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  manager->AddFuncGraph(sub_graph);
  return {sub_graph, orig_inputs, orig_outputs};
}

void FFTSNodeModify::SetKernelBuildInfoForFFTSNode(const AnfNodePtr &node, const AnfNodePtrList &orig_inputs,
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

AnfNodePtr FFTSNodeModify::CreateFFTSNode(const FuncGraphPtr &orig_graph, const FuncGraphPtr &sub_graph,
                                          const AnfNodePtrList &orig_inputs, const AnfNodePtrList &orig_outputs) {
  std::vector<AnfNodePtr> ffts_inputs{NewValueNode(std::make_shared<Primitive>(kFFTSOpName))};
  ffts_inputs.insert(ffts_inputs.end(), orig_inputs.begin(), orig_inputs.end());
  auto ffts_node = orig_graph->NewCNode(ffts_inputs);
  MS_EXCEPTION_IF_NULL(ffts_node);
  ffts_node->set_abstract(sub_graph->output()->abstract());
  common::AnfAlgo::SetNodeAttr(kAttrThreadMode, MakeValue(uint32_t(ThreadMode::kThreadManual)), ffts_node);
  common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id_), ffts_node);
  common::AnfAlgo::SetNodeAttr(kAttrFftsGraph, MakeValue(sub_graph), ffts_node);
  SetKernelBuildInfoForFFTSNode(ffts_node, orig_inputs, orig_outputs);
  return ffts_node;
}

void FFTSNodeModify::ReplaceWithFFTSNode(const FuncGraphPtr &orig_graph, const AnfNodePtr &ffts_node,
                                         const AnfNodePtrList &orig_outputs) {
  MS_EXCEPTION_IF_NULL(orig_graph);
  auto manager = orig_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  // single output
  if (orig_outputs.size() == 1) {
    (void)manager->Replace(orig_outputs[0], ffts_node);
    return;
  }
  // multi output
  for (size_t out_idx = 0; out_idx < orig_outputs.size(); out_idx++) {
    auto getitem = CreatTupleGetItemNode(orig_graph, ffts_node, out_idx);
    (void)manager->Replace(orig_outputs[out_idx], getitem);
  }
}

void FFTSNodeModify::BuildAndReplaceWithFFTSNode(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "FFTSPlus BuildAndReplaceWithFFTSNode start for graph " << std::to_string(graph->graph_id())
               << " , scope " << scope_id_;
  auto [sub_graph, orig_inputs, orig_outputs] = BuildFFTSSubGraphWithNodes(graph);
  auto ffts_node = CreateFFTSNode(graph, sub_graph, orig_inputs, orig_outputs);
  ReplaceWithFFTSNode(graph, ffts_node, orig_outputs);
  MS_LOG(INFO) << "FFTSPlus BuildAndReplaceWithFFTSNode end for graph " << std::to_string(graph->graph_id())
               << " , scope " << scope_id_;
}
}  // namespace opt
}  // namespace mindspore
