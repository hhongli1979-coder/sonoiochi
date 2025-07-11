/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "frontend/optimizer/jit_grad/compile_grad_graphs.h"

#include <memory>
#include <unordered_set>
#include "frontend/optimizer/jit_grad/bprop_generator.h"
#include "frontend/optimizer/ad/grad.h"
#include "frontend/optimizer/irpass/check_invalid_view_inplace_dout.h"
#include "pipeline/jit/ps/executor/jit_executor_py.h"
#include "pipeline/jit/ps/resource.h"
#include "mindspore/ccsrc/include/common/pynative/adapter.h"

namespace mindspore {
namespace opt {
mindspore::HashMap<std::string, FuncGraphPtr> original_bprop_graph;
std::unordered_set<std::string> check_invalid_dout_bprop_graph;

std::pair<FuncGraphPtr, FuncGraphPtr> GenerateBpropAndForwardGraph(const FuncGraphPtr &fprop_graph,
                                                                   const std::string &phase,
                                                                   bool need_reuse_forward_node) {
  MS_EXCEPTION_IF_NULL(fprop_graph);
  auto primal_fg_iter = fprop_graph->transforms().find("primal");
  if (primal_fg_iter == fprop_graph->transforms().end()) {
    MS_LOG(EXCEPTION) << "Cannot find primal func graph for fprop: " << fprop_graph->ToString();
  }
  auto primal_graph = primal_fg_iter->second.func_graph();
  MS_EXCEPTION_IF_NULL(primal_graph);
  BpropGeneratorPtr jit_adgrad_processer =
    std::make_shared<BpropGenerator>(fprop_graph, primal_graph, need_reuse_forward_node);
  MS_LOG(INFO) << "Start generating brop graph.";
  auto bprop_fg = jit_adgrad_processer->GenerateBpropGraph();
  jit_adgrad_processer->EraseUnusedReuseCNode(bprop_fg);
  MS_LOG(INFO) << "Start generating forward graph.";
  auto forward_fg = jit_adgrad_processer->GenerateForwardGraph();
  const auto &bprop_fg_before_opt = jit_adgrad_processer->GetBpropGraphBeforeOpt();
  if (bprop_fg_before_opt != nullptr) {
    original_bprop_graph[phase] = bprop_fg_before_opt;
  }
  return {forward_fg, bprop_fg};
}

void GenerateGradJitGraph(const pipeline::ResourcePtr &resource, const std::string &phase) {
  pipeline::ExecutorPyPtr graph_executor = pipeline::GetExecutor(phase);
  MS_EXCEPTION_IF_NULL(graph_executor);
  MS_LOG(INFO) << "The phase of current pipeline graph is: " << phase;

  MS_EXCEPTION_IF_NULL(resource);
  // Get forward graph and do adgrad get fprop graphs
  FuncGraphPtr jit_forward_graph = resource->func_graph();

  // Get top cell recompute flag
  py::object input = resource->source_input();
  if (input != py::none() && py::hasattr(input, opt::kOutputNoRecompute)) {
    MS_LOG(INFO) << "Top cell with recompute flag, do not do recompute again in gradjit, cell: " << py::str(input);
    jit_forward_graph->set_flag(opt::kTopCellWithRecompute, true);
  }

  bool is_view_inplace = resource->is_pynative_grad_view_inplace();
  auto fprop_graph = ad::Grad(jit_forward_graph, opt::Optimizer::MakeEmptyOptimizer(resource), true,
                              ad::BpropAutoMonadLevel::kLevelNone, is_view_inplace);
  MS_EXCEPTION_IF_NULL(fprop_graph);

  // Generate forward graph and bprop graph
  auto [forward_fg, bprop_fg] = GenerateBpropAndForwardGraph(fprop_graph, phase);
  MS_LOG(INFO) << "Finish generating gradjit graphs.";

  auto manager = resource->manager();
  MS_EXCEPTION_IF_NULL(manager);
  manager->KeepRoots({forward_fg});
  resource->set_func_graph(forward_fg);
  forward_fg->set_modify_output(true);

  // Record infos for gradjit during execution
  pynative::PyNativeAdapter::SetGraphPhase(phase);
  graph_executor->SetJitBpropGraph(bprop_fg, phase);
}

void InvalidDoutCheckExecute(const std::string &cache_key, const std::vector<bool> &need_grads) {
  auto check_invalid_dout_level = common::GetCompileConfig("CHECK_INVALID_VIEW_INPLACE_DOUT_LEVEL");
  if (check_invalid_dout_level != "" && check_invalid_dout_level != opt::irpass::kCheckDoutLevelSceneOne) {
    return;
  }
  const auto &it_for_ori_bprop_graph = original_bprop_graph.find(cache_key);
  if (it_for_ori_bprop_graph == original_bprop_graph.end()) {
    return;
  }
  // Using cache_key and need_grad_indexes as final key to get check result
  std::ostringstream oss;
  oss << cache_key;
  for (bool b : need_grads) {
    oss << (b ? '1' : '0');
  }
  std::string check_dout_key = oss.str();
  // Has checked before and passed, same func_graph and same need_grad_indexes
  if (check_invalid_dout_bprop_graph.find(check_dout_key) != check_invalid_dout_bprop_graph.end()) {
    return;
  }
  auto original_bprop = it_for_ori_bprop_graph->second;
  MS_EXCEPTION_IF_NULL(original_bprop);
  MS_LOG(INFO) << "Do invalid view inpalce dout check for cache_key: " << check_dout_key;
  mindspore::opt::irpass::CheckBpropGraphHasInvalidDoutHelper(original_bprop, need_grads);
  check_invalid_dout_bprop_graph.insert(check_dout_key);
}

void ClearInvalidViewDoutCheck() {
  original_bprop_graph.clear();
  check_invalid_dout_bprop_graph.clear();
}

}  // namespace opt
}  // namespace mindspore
