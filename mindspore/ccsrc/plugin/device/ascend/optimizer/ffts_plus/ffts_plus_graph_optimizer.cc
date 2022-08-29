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

#include "plugin/device/ascend/optimizer/ffts_plus/ffts_plus_graph_optimizer.h"
#include <dlfcn.h>
#include <vector>
#include "include/common/thread_pool.h"
#include "include/common/debug/anf_ir_dump.h"
#include "utils/anf_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/partition/graph_partition.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib_manager.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/ffts_plus_graph_modify.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/ffts_node/ffts_node_modify.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/pgm.h"
#include "plugin/device/ascend/optimizer/ffts_plus/checker/checker.h"
#include "plugin/device/ascend/optimizer/ffts_plus/cut_plan/op_cut_id.h"

namespace mindspore {
namespace opt {
HashMap<int64_t, AnfNodePtrList> FFTSPlusGraphOptimizer::GetScopeNodes(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  HashMap<int64_t, AnfNodePtrList> scope_nodes;
  auto nodes = TopoSort(graph->get_return());
  for (auto &node : nodes) {
    uint32_t scope_id = 0;
    if (GetThreadScopeIdFromNode(node, &scope_id)) {
      scope_nodes[scope_id].push_back(node);
    }
  }
  return scope_nodes;
}

bool FFTSPlusGraphOptimizer::QueryKnowledgeLib(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start query knowledge lib for graph " << graph->graph_id() << ".";

#ifdef ENABLE_DUMP_IR
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  bool save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  if (save_graphs) {
    DumpIR("ffts_optimization/hwopt_d_ffts_knowledge_lib_query_" + std::to_string(graph->graph_id()) + ".ir", graph,
           true);
  }
#endif

  MS_EXCEPTION_IF_NULL(graph);
  FFTSKnowledgeLibPtr knowledge_lib;
  auto ret = FFTSKnowledgeLibManager::GetInstance().Query(graph, &knowledge_lib);
  if (ret) {
    std::lock_guard<std::mutex> lock(mutex_);
    ffts_knowledge_libs_[graph->graph_id()] = knowledge_lib;
  }

  MS_LOG(INFO) << "Current graph query result is " << ret << ", graph id is " << graph->graph_id();
  MS_LOG(INFO) << "[FFTSPlus] End query knowledge lib for graph " << graph->graph_id() << ".";
  return ret;
}

void FFTSPlusGraphOptimizer::UpdateKonwledgeLibByCutPlan(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start update cut_plan for graph " << graph->graph_id() << ".";
  if (!CheckCutInfoValid(graph)) {
    return;
  }
  auto &knowledge_lib = ffts_knowledge_libs_[graph->graph_id()];
  const auto &graph_cut_plan = ffts_valid_cut_plans_[graph->graph_id()];
  for (const auto &node_cut_plan : graph_cut_plan) {
    FFTSNodeInfo node_info;
    if (!knowledge_lib->GetNodeInfo(node_cut_plan.first, &node_info)) {
      continue;
    }
    if (!CheckNAxisCutTypeAndValue(node_cut_plan.second, &node_info)) {
      continue;
    }
    knowledge_lib->SetNodeInfo(node_cut_plan.first, node_info);
    CheckAndUpdateCutPlan(node_info, node_cut_plan.second);
  }
  MS_LOG(INFO) << "[FFTSPlus] End update cut_plan for graph " << graph->graph_id() << ".";
}

void FFTSPlusGraphOptimizer::FilterAndGenerateCutPlan(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start get valid cut plan for graph " << graph->graph_id() << ".";

  // set cut id
  auto cut_id_processer = std::make_unique<OpCutId>(graph);
  MS_EXCEPTION_IF_NULL(cut_id_processer);
  cut_id_processer->SetOpCutId();
  const auto &node_cut_id = cut_id_processer->NodeCutId();
  if (node_cut_id.empty()) {
    MS_LOG(INFO) << "Has not valid node cut.";
    return;
  }

  // get cut plan with op slice info
  FFTSCutPlanInfo graph_cut_plan;
  auto nodes = TopoSort(graph->get_return());
  for (const auto &node : nodes) {
    if (!AnfUtils::IsRealCNodeKernel(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto iter = node_cut_id.find(cnode);
    if (iter == node_cut_id.end() || iter->second.empty()) {
      continue;
    }
    kernel::OpCalcInfo op_calc_info;
    if (!kernel::OpSliceUtil::GetOpSliceInfo(cnode, op_calc_info)) {
      continue;
    }
    auto node_cut_plan_info = std::make_shared<NodeCutPlanInfo>(cnode);
    if (!ParseOpCutInfo(node, op_calc_info, iter->second, node_cut_plan_info)) {
      continue;
    }

    graph_cut_plan[cnode->fullname_with_scope()] = node_cut_plan_info;
  }

  // update cut plan with ffts knowledge lib
  std::lock_guard<std::mutex> lock(mutex_);
  ffts_valid_cut_plans_[graph->graph_id()] = std::move(graph_cut_plan);
  MS_LOG(INFO) << "[FFTSPlus] End get valid cut plan for graph " << graph->graph_id() << ".";
}

void FFTSPlusGraphOptimizer::OnlineTuning(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start PGM for online tuning with graph " << graph->graph_id() << ".";
  auto knowledge_lib = pgm_.Tune(*graph);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ffts_knowledge_libs_.insert_or_assign(graph->graph_id(), std::move(knowledge_lib));
  }
  MS_LOG(INFO) << "[FFTSPlus] PGM finished with graph " << graph->graph_id() << ".";
}

bool FFTSPlusGraphOptimizer::CheckCutInfoValid(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  if (ffts_knowledge_libs_.count(graph->graph_id()) == 0) {
    MS_LOG(INFO) << "Current graph lack knowledge lib, graph id is " << graph->graph_id();
    return false;
  }
  if (ffts_valid_cut_plans_.count(graph->graph_id()) == 0) {
    MS_LOG(INFO) << "Current graph lack valid cutplan, graph id is " << graph->graph_id();
    return false;
  }
  return true;
}

void FFTSPlusGraphOptimizer::ModifyGraph(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  if (!CheckCutInfoValid(graph)) {
    MS_LOG(INFO) << "[FFTSPlus] Skip slice node for graph " << graph->graph_id() << ".";
    return;
  }

  MS_LOG(INFO) << "[FFTSPlus] Start slice node for graph " << graph->graph_id() << ".";

  FFTSPlusGraphModify(graph, ffts_knowledge_libs_[graph->graph_id()], ffts_valid_cut_plans_[graph->graph_id()]);

#ifdef ENABLE_DUMP_IR
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  bool save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  if (save_graphs) {
    DumpIR("ffts_optimization/hwopt_d_ffts_after_slice_node_" + std::to_string(graph->graph_id()) + ".ir", graph, true);
  }
#endif

  MS_LOG(INFO) << "[FFTSPlus] End slice node for graph " << graph->graph_id() << ".";
}

void FFTSPlusGraphOptimizer::GenerateFFTSNode(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  if (!CheckCutInfoValid(graph)) {
    MS_LOG(INFO) << "[FFTSPlus] Skip create ffts node for graph " << graph->graph_id() << ".";
    return;
  }

  MS_LOG(INFO) << "[FFTSPlus] Start create ffts node for graph " << graph->graph_id() << ".";

  auto scope_nodes_map = GetScopeNodes(graph);
  for (const auto &[scope_id, scope_nodes] : scope_nodes_map) {
    auto ffts_node_modify = std::make_shared<FFTSNodeModify>(scope_id, scope_nodes);
    ffts_node_modify->BuildAndReplaceWithFFTSNode(graph);
  }

#ifdef ENABLE_DUMP_IR
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  bool save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  if (save_graphs) {
    DumpIR("ffts_optimization/hwopt_d_ffts_after_genarate_fftsop_" + std::to_string(graph->graph_id()) + ".ir", graph,
           true);
  }
#endif

  MS_LOG(INFO) << "[FFTSPlus] End create ffts node for graph " << graph->graph_id() << ".";
}

void FFTSPlusGraphOptimizer::OptimizeSubGraph(const KernelGraphPtr &subgraph) {
  MS_EXCEPTION_IF_NULL(subgraph);
  // Step1: Konwledge lib query.
  bool ret = QueryKnowledgeLib(subgraph);

  // Step2: Get valid cutplan.
  FilterAndGenerateCutPlan(subgraph);

  // Step3: TODO(pgm): Online tuning.
  static const bool pgm_enabled = common::GetEnv("MS_ENABLE_PGM") == "1";
  if (!ret && pgm_enabled) {
    OnlineTuning(subgraph);
  }

  // Step4: Update valid cutplan.
  UpdateKonwledgeLibByCutPlan(subgraph);

  // Step5: Modify graph(Split+Concat/Reduce).
  ModifyGraph(subgraph);

  // Step6: TODO(ffts): Validity verification.

  // Step7: Create ffts node.
  GenerateFFTSNode(subgraph);
}

void FFTSPlusGraphOptimizer::OptimizeGraph(const KernelGraphPtr &kernel_graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start Optimize graph " << kernel_graph->graph_id() << ".";
  MS_EXCEPTION_IF_NULL(kernel_graph);
  // cppcheck-suppress *
  auto manager = Manage(kernel_graph, true);
  // Pre partition
  std::vector<KernelGraphPtr> subgraph_list;
  auto partition = GraphPartition();
  // TODO(jiaorui): debug and remember to delete
  if (common::GetEnv("DISABLE_PRE_PARTITION") == "1") {
    subgraph_list.push_back(kernel_graph);
  } else {
    subgraph_list = partition.Partition(kernel_graph);
  }

  const std::string kOpsProtoSoPath = "/usr/local/Ascend/latest/opp/op_proto/built-in/libopsproto.so";
  auto handle = dlopen(kOpsProtoSoPath.c_str(), RTLD_NOW | RTLD_NODELETE);
  if (handle == nullptr) {
    MS_LOG(EXCEPTION) << "Load libopsproto.so failed, please check the path " << kOpsProtoSoPath;
  }

  size_t thread_num = common::ThreadPool::GetInstance().GetSyncRunThreadNum();
  bool enable_multi_thread = (subgraph_list.size() > 1) && (thread_num > subgraph_list.size());
  if (enable_multi_thread) {
    MS_LOG(INFO) << "Enable multi threads.";
    std::vector<common::Task> tasks;
    for (auto &subgraph : subgraph_list) {
      auto task = [this, &subgraph]() {
        this->OptimizeSubGraph(subgraph);
        return common::SUCCESS;
      };
      (void)tasks.emplace_back(task);
    }
    common::ThreadPool::GetInstance().SyncRun(tasks);
  } else {
    MS_LOG(INFO) << "Run single mode.";
    for (const auto &subgraph : subgraph_list) {
      OptimizeSubGraph(subgraph);
    }
  }

  dlclose(handle);

  // Merge subgraph.
  if (common::GetEnv("DISABLE_PRE_PARTITION") != "1") {
    partition.MergeSubGraph(kernel_graph);
  }
  MS_LOG(INFO) << "[FFTSPlus] End Optimize graph " << kernel_graph->graph_id() << ".";
}
}  // namespace opt
}  // namespace mindspore
