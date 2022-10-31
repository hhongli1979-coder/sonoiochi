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
#include "plugin/device/ascend/optimizer/ffts_plus/common/slice_info.h"

namespace mindspore {
namespace opt {
namespace {
constexpr auto kAttrGraphInputIdx = "graph_input_idx";
constexpr auto kAttrGraphOutputIdx = "graph_output_idx";
constexpr auto kFFTSStubOutputOpName = "FFTSStubOutput";

std::string PrintNodesName(const AnfNodePtrList &nodes) {
  std::ostringstream oss;
  for (const auto &node : nodes) {
    oss << "\n" << node->fullname_with_scope();
  }
  return oss.str();
}

bool CheckUpdateStateInputHasOtherNode(const AnfNodePtr &update_state, const AnfNodePtrList &scope_nodes) {
  auto update_state_cnode = update_state->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(update_state_cnode);
  for (size_t i = 2; i < update_state_cnode->size(); ++i) {
    if (std::find(scope_nodes.begin(), scope_nodes.end(), update_state_cnode->input(i)) == scope_nodes.end()) {
      return true;
    }
  }
  return false;
}

std::tuple<AnfNodePtrList, AnfNodePtrList> GetInputsInAndOutScope(const CNodePtr &update_state,
                                                                  const AnfNodePtrList &scope_nodes) {
  AnfNodePtrList inputs_in_scope;
  AnfNodePtrList inputs_not_in_scope;
  for (size_t i = 2; i < update_state->size(); ++i) {
    auto input_node = update_state->input(i);
    if (std::find(scope_nodes.begin(), scope_nodes.end(), input_node) == scope_nodes.end()) {
      inputs_not_in_scope.push_back(input_node);
    } else {
      inputs_in_scope.push_back(input_node);
    }
  }
  return {inputs_in_scope, inputs_not_in_scope};
}

CNodePtr CreateUpdateState(const FuncGraphPtr &graph, const AnfNodePtr &umonad, const AnfNodePtrList &real_inputs) {
  AnfNodePtrList update_state_inputs = {NewValueNode(prim::kPrimUpdateState), umonad};
  (void)update_state_inputs.insert(update_state_inputs.end(), real_inputs.begin(), real_inputs.end());
  auto update_state_cnode = graph->NewCNode(update_state_inputs);
  update_state_cnode->set_abstract(kUMonad->ToAbstract());
  return update_state_cnode;
}

bool NeedAddInput(const AnfNodePtr &input_node, const AnfNodePtrList &scope_nodes) {
  return (input_node->isa<CNode>() &&
          std::find(scope_nodes.begin(), scope_nodes.end(), input_node) == scope_nodes.end()) ||
         (input_node->isa<Parameter>() && input_node->cast<ParameterPtr>()->name().find("pld_") == 0);
}
}  // namespace

AnfNodePtr FFTSNodeModify::CreateSubGraphInputNode(const KernelGraphPtr &graph, const AnfNodePtr &orig_node,
                                                   size_t input_idx) {
  auto input_node = graph->NewCNode({NewValueNode(std::make_shared<Primitive>(kSubGraphInputOpName))});
  MS_EXCEPTION_IF_NULL(input_node);
  input_node->set_abstract(orig_node->abstract());
  common::AnfAlgo::SetNodeAttr(kAttrGraphInputIdx, MakeValue(input_idx), input_node);
  return input_node;
}

AnfNodePtr FFTSNodeModify::CreateFFTSStubOutput(const KernelGraphPtr &graph, const AnfNodePtr &orig_node,
                                                size_t output_idx) {
  auto output_node = graph->NewCNode({NewValueNode(std::make_shared<Primitive>(kFFTSStubOutputOpName))});
  MS_EXCEPTION_IF_NULL(output_node);
  output_node->set_abstract(orig_node->abstract());
  common::AnfAlgo::SetNodeAttr(kAttrGraphOutputIdx, MakeValue(output_idx), output_node);
  return output_node;
}

void FFTSNodeModify::ExtendDepend(const AnfNodePtr &node, const FuncGraphManagerPtr &manager,
                                  AnfNodePtrList *scope_nodes) {
  MS_EXCEPTION_IF_NULL(node);
  auto depend = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(depend);
  size_t input_num_in_scope = 0;
  for (size_t i = 1; i < depend->size(); ++i) {
    if (std::find(scope_nodes_.begin(), scope_nodes_.end(), depend->input(i)) != scope_nodes_.end()) {
      ++input_num_in_scope;
    }
  }
  if (input_num_in_scope == 0) {
    // no input of depend is scope node, don't extend depend into scope
    return;
  }
  if (input_num_in_scope == 1) {
    // only one input of depend is scope node, extend depend into scope when depend user nodes have scope node,
    // there will be an ring after FFTSOp if not extend
    auto used_node_indexes = manager->node_users()[node];
    for (const auto &node_index : used_node_indexes) {
      if (std::find(scope_nodes_.begin(), scope_nodes_.end(), node_index.first) != scope_nodes_.end()) {
        scope_nodes->push_back(node);
        return;
      }
    }
  } else {
    // both input of depend is scope node, extend depend into scope
    scope_nodes->push_back(node);
  }
}

AnfNodePtrList FFTSNodeModify::CheckAndReorderUpdateStates(const AnfNodePtrList &update_state_nodes) {
  const size_t update_state_size = update_state_nodes.size();
  AnfNodePtrList reorder_update_states;
  std::vector<size_t> output_index_in_orig_list(update_state_nodes.size(), update_state_size);
  size_t start_index = update_state_size;
  for (size_t i = 0; i < update_state_size; ++i) {
    auto update_state = update_state_nodes[i]->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(update_state);
    auto input_node = update_state->input(1);
    auto input_iter = std::find_if(update_state_nodes.begin(), update_state_nodes.end(),
                                   [input_node](const AnfNodePtr &node) { return input_node == node; });
    if (input_iter == update_state_nodes.end()) {
      if (start_index != update_state_size) {
        MS_LOG(EXCEPTION) << "UpdateStates not continuous!" << PrintNodesName(update_state_nodes);
      }
      start_index = i;
    } else {
      size_t input_index = LongToSize(std::distance(update_state_nodes.begin(), input_iter));
      if (output_index_in_orig_list[input_index] != update_state_size) {
        MS_LOG(EXCEPTION) << "UpdateStates not continuous!" << PrintNodesName(update_state_nodes);
      }
      output_index_in_orig_list[input_index] = i;
    }
  }
  if (start_index == update_state_size) {
    MS_LOG(EXCEPTION) << "UpdateStates form an ring!" << PrintNodesName(update_state_nodes);
  }
  size_t next_index = start_index;
  for (size_t i = 0; i < update_state_size; i++) {
    reorder_update_states.push_back(update_state_nodes[next_index]);
    next_index = output_index_in_orig_list[next_index];
  }
  return reorder_update_states;
}

void FFTSNodeModify::CheckIntermediateUpdateStateInput(const AnfNodePtrList &reorder_update_states) {
  for (const auto &update_state : reorder_update_states) {
    if (update_state != reorder_update_states.front() && update_state != reorder_update_states.back()) {
      if (CheckUpdateStateInputHasOtherNode(update_state, scope_nodes_)) {
        MS_LOG(EXCEPTION) << "Intermediate UpdateState has other input  in addition to scope nodes!"
                          << PrintNodesName(reorder_update_states);
      }
    }
  }
}

void FFTSNodeModify::ConstructUpdateStatesInOutScope(const FuncGraphPtr &graph, const FuncGraphManagerPtr &manager,
                                                     const AnfNodePtrList &reorder_update_states,
                                                     AnfNodePtrList *scope_nodes) {
  // 1.before
  // u2 = UpdateState1(u1, A_scope, B);
  // u3 = UpdateState2(u2, C_scope);
  // u4 = UpdateState3(u3, D_scope, E);
  // 2.after, split UpdateState that some in scope and some not
  // UpdateState in scope:
  // u2_ = UpdateState1_(u1, A_scope);
  // u3 = UpdateState2(u2_, C_scope);
  // u4_ = UpdateState3_(u3, D_scope);
  // UpdateState not in scope:
  // u2 = UpdateState1(u1, B);           // B is in front of FFTSOp(C_scope)
  // u4 = UpdateState3(u2, FFTSOp, E);   // E is parallel with FFTSOp(D_scope)
  AnfNodePtr last_us_umonad_input = nullptr;
  for (const auto &node : reorder_update_states) {
    auto orig_update_state = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(orig_update_state);
    if (orig_update_state == reorder_update_states.front()) {
      if (CheckUpdateStateInputHasOtherNode(orig_update_state, scope_nodes_)) {
        auto [inputs_in_scope, inputs_not_in_scope] = GetInputsInAndOutScope(orig_update_state, scope_nodes_);
        auto us_in_scope = CreateUpdateState(graph, orig_update_state->input(1), inputs_in_scope);
        auto us_not_in_scope = CreateUpdateState(graph, orig_update_state->input(1), inputs_not_in_scope);
        scope_nodes->push_back(us_in_scope);
        manager->Replace(orig_update_state, us_in_scope);
        last_us_umonad_input = us_not_in_scope;
      } else {
        scope_nodes->push_back(orig_update_state);
        last_us_umonad_input = orig_update_state->input(1);
      }
    } else if (orig_update_state == reorder_update_states.back()) {
      if (CheckUpdateStateInputHasOtherNode(orig_update_state, scope_nodes_)) {
        auto [inputs_in_scope, inputs_not_in_scope] = GetInputsInAndOutScope(orig_update_state, scope_nodes_);
        auto us_in_scope = CreateUpdateState(graph, orig_update_state->input(1), inputs_in_scope);
        auto us_not_in_scope = CreateUpdateState(graph, last_us_umonad_input, inputs_not_in_scope);
        scope_nodes->push_back(us_in_scope);
        last_us_in_scope_ = us_in_scope;
        next_us_not_in_scope_ = us_not_in_scope;
        manager->Replace(orig_update_state, us_not_in_scope);
      } else {
        scope_nodes->push_back(orig_update_state);
        last_us_in_scope_ = orig_update_state;
        for (auto node_user : manager->node_users()[orig_update_state]) {
          if (IsPrimitiveCNode(node_user.first, prim::kPrimUpdateState)) {
            next_us_not_in_scope_ = node_user.first;
            break;
          }
        }
        manager->Replace(orig_update_state, last_us_umonad_input);
      }
    } else {
      scope_nodes->push_back(orig_update_state);
    }
  }
}

void FFTSNodeModify::ExtendUpdateStates(const FuncGraphPtr &graph, const FuncGraphManagerPtr &manager,
                                        const AnfNodePtrList &update_state_nodes, AnfNodePtrList *scope_nodes) {
  const size_t update_state_size = update_state_nodes.size();
  if (update_state_size == 0 || update_state_size == 1) {
    return;
  }
  // check if update_state_nodes is continuous and reorder update states
  AnfNodePtrList reorder_update_states = CheckAndReorderUpdateStates(update_state_nodes);

  // check if other update state(except start/end) has input in addition to scope nodes,
  // if so, there will be an ring after FFTSOp
  CheckIntermediateUpdateStateInput(reorder_update_states);

  // extend update_state_nodes into scope, and process start/end updatestate if it has input in addition to scope nodes
  ConstructUpdateStatesInOutScope(graph, manager, reorder_update_states, scope_nodes);
}

void FFTSNodeModify::ExtendScopeNodes(const FuncGraphPtr &graph, const FuncGraphManagerPtr &manager) {
  const auto &node_users = manager->node_users();
  auto scope_nodes = scope_nodes_;
  HashSet<AnfNodePtr> visited;
  std::vector<AnfNodePtr> update_state_nodes;
  for (const auto &scope_node : scope_nodes_) {
    auto used_node_indexes = node_users.at(scope_node);
    for (auto node_index : used_node_indexes) {
      const auto &node = node_index.first;
      if (visited.find(node) != visited.end()) {
        continue;
      }
      visited.insert(node);
      auto node_name = common::AnfAlgo::GetCNodeName(node);
      if (node_name == prim::kPrimTupleGetItem->name()) {
        scope_nodes.push_back(node);
      } else if (node_name == prim::kPrimDepend->name()) {
        ExtendDepend(node, manager, &scope_nodes);
      } else if (node_name == prim::kPrimUpdateState->name()) {
        update_state_nodes.push_back(node);
      }
    }
  }
  ExtendUpdateStates(graph, manager, update_state_nodes, &scope_nodes);
  // extend updatestates in the end of scope_nodes or reorder later to keep updatestate in the end of inputs
  scope_nodes_ = scope_nodes;
}

bool FFTSNodeModify::CheckCircle(const FuncGraphPtr &orig_graph, const AnfNodePtrList &orig_inputs) {
  HashSet<AnfNodePtr> visited_nodes;
  bool has_circle = false;
  for (const auto &input_node : orig_inputs) {
    if (IsDepend(*orig_graph, input_node, scope_nodes_, &visited_nodes)) {
      has_circle = true;
      break;
    }
  }
  return has_circle;
}

// check loop formation, create SubGraphInputs/StubFFTSOutput and return (orig_inputs, orig_outputs, stub_outputs),
// in ffts subgraph we have SubGraphInput->scope_nodes (include orig_outputs as graph output),
// in orig graph we have orig_inputs->FFTSOp->... (StubFFTSOutput is used to be replaced by FFTSOp later)
std::tuple<AnfNodePtrList, AnfNodePtrList, AnfNodePtrList, AnfNodePtrList> FFTSNodeModify::GetInputOutputList(
  const KernelGraphPtr &orig_graph, const FuncGraphManagerPtr &manager) {
  AnfNodePtrList orig_inputs;
  AnfNodePtrList orig_outputs;
  AnfNodePtrList subgraph_inputs;
  AnfNodePtrList stub_outputs;
  HashMap<AnfNodePtr, AnfNodePtr> subgraph_input_ref_map;
  const auto scope_nodes = scope_nodes_;
  for (const auto &scope_node : scope_nodes) {
    auto scope_cnode = scope_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(scope_cnode);
    // get orig inputs and create SubGraphInputst, note that since updatestates are in the end of scope_nodes_,
    // so the updatestate will be in the end of orig_inputs naturally
    for (size_t i = 1; i < scope_cnode->size(); ++i) {
      auto input_node = scope_cnode->input(i);
      if (NeedAddInput(input_node, scope_nodes)) {
        AnfNodePtr sub_graph_input;
        if (subgraph_input_ref_map.find(input_node) == subgraph_input_ref_map.end()) {
          sub_graph_input = CreateSubGraphInputNode(orig_graph, input_node, orig_inputs.size());
          subgraph_input_ref_map[input_node] = sub_graph_input;
          scope_nodes_.push_back(sub_graph_input);
          subgraph_inputs.push_back(sub_graph_input);
          orig_inputs.push_back(input_node);
        } else {
          sub_graph_input = subgraph_input_ref_map[input_node];
        }
        manager->SetEdge(scope_cnode, i, sub_graph_input);
      }
    }
    // get orig outputs and create tmp StubFFTSOutput
    bool has_output = false;
    auto use_nodes = manager->node_users()[scope_node];
    for (const auto &use_node : use_nodes) {
      if (std::find(scope_nodes.begin(), scope_nodes.end(), use_node.first) == scope_nodes.end()) {
        if (!has_output) {
          stub_outputs.push_back(CreateFFTSStubOutput(orig_graph, scope_node, orig_outputs.size()));
          orig_outputs.push_back(scope_node);
          has_output = true;
        }
        manager->SetEdge(use_node.first, use_node.second, stub_outputs.back());
      }
    }
  }

  if (CheckCircle(orig_graph, orig_inputs)) {
    MS_LOG(EXCEPTION) << "Circle exists when generate FFTSOp!";
  }
  return {orig_inputs, orig_outputs, subgraph_inputs, stub_outputs};
}

FuncGraphPtr FFTSNodeModify::BuildFFTSSubGraph(const AnfNodePtrList &subgraph_inputs,
                                               const AnfNodePtrList &orig_outputs, const FuncGraphManagerPtr &manager) {
  auto sub_graph = std::make_shared<session::KernelGraph>();
  // TODO(ycj): graph id
  static size_t graph_id = 1000;
  sub_graph->set_graph_id(graph_id++);
  for (const auto &scope_node : scope_nodes_) {
    scope_node->set_func_graph(sub_graph);
    AnfAlgo::SetGraphId(sub_graph->graph_id(), scope_node.get());
  }
  sub_graph->SetGraphInputs(subgraph_inputs);
  AnfNodePtr graph_output;
  if (orig_outputs.size() > 1) {
    // insert make_tuple for graph output when output size > 1
    graph_output = CreateMakeTupleNode(sub_graph, orig_outputs);
  } else if (orig_outputs.size() == 1) {
    graph_output = orig_outputs[0];
  } else {
    MS_LOG(EXCEPTION) << "Graph output size should not be 0.";
  }
  if (last_us_in_scope_ != nullptr) {
    AnfNodePtrList depend_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())), graph_output,
                                    last_us_in_scope_};
    auto depend = sub_graph->NewCNode(depend_inputs);
    depend->set_abstract(graph_output->abstract());
    graph_output = depend;
  }
  sub_graph->set_output(graph_output);
  manager->AddFuncGraph(sub_graph);
  return sub_graph;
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

CNodePtr FFTSNodeModify::CreateFFTSNode(const KernelGraphPtr &orig_graph, const FuncGraphPtr &sub_graph,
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

void FFTSNodeModify::ReplaceWithFFTSNode(const FuncGraphPtr &orig_graph, const FuncGraphManagerPtr &manager,
                                         const AnfNodePtr &ffts_node, const AnfNodePtrList &stub_outputs) {
  MS_EXCEPTION_IF_NULL(orig_graph);
  if (next_us_not_in_scope_ != nullptr) {
    manager->AddEdge(next_us_not_in_scope_, ffts_node);
  }
  // single output
  if (stub_outputs.size() == 1) {
    (void)manager->Replace(stub_outputs[0], ffts_node);
    return;
  }
  // multi output
  for (size_t out_idx = 0; out_idx < stub_outputs.size(); out_idx++) {
    auto getitem = CreatTupleGetItemNode(orig_graph, ffts_node, out_idx);
    (void)manager->Replace(stub_outputs[out_idx], getitem);
  }
}

void FFTSNodeModify::BuildAndReplaceWithFFTSNode(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_LOG(INFO) << "FFTSPlus BuildAndReplaceWithFFTSNode start for graph " << std::to_string(graph->graph_id())
               << " , scope " << scope_id_;
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  ExtendScopeNodes(graph, manager);
  auto [orig_inputs, orig_outputs, subgraph_inputs, stub_outputs] = GetInputOutputList(graph, manager);
  auto sub_graph = BuildFFTSSubGraph(subgraph_inputs, orig_outputs, manager);
  auto ffts_node = CreateFFTSNode(graph, sub_graph, orig_inputs, orig_outputs);
  ReplaceWithFFTSNode(graph, manager, ffts_node, stub_outputs);
  MS_LOG(INFO) << "FFTSPlus BuildAndReplaceWithFFTSNode end for graph " << std::to_string(graph->graph_id())
               << " , scope " << scope_id_;
}
}  // namespace opt
}  // namespace mindspore
