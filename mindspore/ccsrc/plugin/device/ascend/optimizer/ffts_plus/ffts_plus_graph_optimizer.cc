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
#include <vector>
#include "include/common/thread_pool.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/partition/graph_partition.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib_manager.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/ffts_plus_graph_modify.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/ffts_node/ffts_node_modify.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/pgm.h"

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

bool FFTSPlusGraphOptimizer::KnowledgeLibQuery(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start query knowledge lib for graph " << graph->graph_id() << ".";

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

void FFTSPlusGraphOptimizer::VerifyPreProcess(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start get valid cut plan for graph" << graph->graph_id() << ".";

  MS_LOG(INFO) << "[FFTSPlus] Start get valid cut plan for graph" << graph->graph_id() << ".";
}

void FFTSPlusGraphOptimizer::OnlineTuning(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start PGM for online tuning with graph: " << graph->graph_id() << ".";
  auto knowledge_lib = pgm_.Tune(*graph);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ffts_knowledge_libs_.insert_or_assign(graph->graph_id(), std::move(knowledge_lib));
  }
  MS_LOG(INFO) << "[FFTSPlus] PGM finished with graph: " << graph->graph_id() << ".";
}

void FFTSPlusGraphOptimizer::ModifyGraph(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start split node for graph " << graph->graph_id() << ".";

  MS_EXCEPTION_IF_NULL(graph);
  if (ffts_knowledge_libs_.count(graph->graph_id()) == 0) {
    MS_LOG(INFO) << "Current graph lack knowledge lib, graph id is" << graph->graph_id();
    return;
  }
  FFTSPlusGraphModify(graph, ffts_knowledge_libs_[graph->graph_id()]);

  MS_LOG(INFO) << "[FFTSPlus] End split node for graph " << graph->graph_id() << ".";
}

void FFTSPlusGraphOptimizer::GenerateFFTSNode(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start create ffts node for graph " << graph->graph_id() << ".";

  MS_EXCEPTION_IF_NULL(graph);
  auto scope_nodes_map = GetScopeNodes(graph);
  for (const auto &[scope_id, scope_nodes] : scope_nodes_map) {
    auto ffts_node_modify = std::make_shared<FFTSNodeModify>(scope_id, scope_nodes);
    ffts_node_modify->BuildAndReplaceWithFFTSNode(graph);
  }

  MS_LOG(INFO) << "[FFTSPlus] End create ffts node for graph " << graph->graph_id() << ".";
}

void FFTSPlusGraphOptimizer::OptimizeSubGraph(const KernelGraphPtr &subgraph) {
  MS_EXCEPTION_IF_NULL(subgraph);
  // Step1: Knowledge lib query.
  const bool ret = KnowledgeLibQuery(subgraph);

  // Step2: TODO(ffts): Get valid opcut.
  VerifyPreProcess(subgraph);

  // Step3: TODO(pgm): Online tuning.
  static const bool pgm_enabled = common::GetEnv("MS_ENABLE_PGM") == "1";
  if (!ret && pgm_enabled) {
    OnlineTuning(subgraph);
  }

  // Step4: Modify graph(Split+Concat/Reduce).
  ModifyGraph(subgraph);

  // Step5: TODO(ffts): Validity verification.

  // Step6: Create ffts node.
  GenerateFFTSNode(subgraph);
}

void FFTSPlusGraphOptimizer::OptimizeGraph(const KernelGraphPtr &kernel_graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start Optimize graph " << kernel_graph->graph_id() << ".";
  MS_EXCEPTION_IF_NULL(kernel_graph);
  // Pre partition
  std::vector<KernelGraphPtr> subgraph_list;
  auto partition = GraphPartition();
  // TODO(jiaorui): debug and remember to delete
  if (common::GetEnv("DISABLE_PRE_PARTITION") == "1") {
    subgraph_list.push_back(kernel_graph);
  } else {
    subgraph_list = partition.Partition(kernel_graph);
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

  // Merge subgraph.
  if (common::GetEnv("DISABLE_PRE_PARTITION") != "1") {
    partition.MergeSubGraph(kernel_graph);
  }
  MS_LOG(INFO) << "[FFTSPlus] End Optimize graph " << kernel_graph->graph_id() << ".";
}
}  // namespace opt
}  // namespace mindspore
