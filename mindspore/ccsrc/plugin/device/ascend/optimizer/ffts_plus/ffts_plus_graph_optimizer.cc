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
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/partition/graph_partition.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib_manager.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/ffts_plus_graph_modify.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/ffts_node/ffts_node_modify.h"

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

void FFTSPlusGraphOptimizer::PrePartitionGraph(const KernelGraphPtr &graph, std::vector<KernelGraphPtr> *sub_graphs) {
  MS_LOG(INFO) << "[FFTSPlus] Start pre partition graph by different kernel type.";

  MS_EXCEPTION_IF_NULL(graph);
  auto partitioner = GraphPartition::GetInstance();
  partitioner.Partition(graph);
  *sub_graphs = partitioner.GetSubComputeGraph(graph);

  MS_LOG(INFO) << "[FFTSPlus] End pre partition graph by different kernel type.";
}

bool FFTSPlusGraphOptimizer::KnowledgeLibQuery(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start query knowledge lib for graph " << graph->graph_id() << ".";

  MS_EXCEPTION_IF_NULL(graph);
  FFTSKnowledgeLibPtr knowledge_lib;
  auto ret = FFTSKnowledgeLibManager::GetInstance().Query(graph, &knowledge_lib);
  if (ret) {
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

void FFTSPlusGraphOptimizer::MergeSubGraph(const KernelGraphPtr &graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start merge subgraph.";

  MS_EXCEPTION_IF_NULL(graph);
  auto partitioner = GraphPartition::GetInstance();
  partitioner.MergeSubGraph(graph);

  MS_LOG(INFO) << "[FFTSPlus] End merge subgraph.";
}

void FFTSPlusGraphOptimizer::OptimizeGraph(const KernelGraphPtr &kernel_graph) {
  MS_LOG(INFO) << "[FFTSPlus] Start Optimize graph " << kernel_graph->graph_id() << ".";
  MS_EXCEPTION_IF_NULL(kernel_graph);
  // Step1: Pre partition
  std::vector<KernelGraphPtr> subgraph_list;
  PrePartitionGraph(kernel_graph, &subgraph_list);

  // Step2: TODO Multi-threads
  for (const auto &subgraph : subgraph_list) {
    // Step3: Konwledge lib query.
    bool ret = KnowledgeLibQuery(subgraph);

    // Step4: TODO Get valid opcut.
    VerifyPreProcess(subgraph);

    // Step5: TODO Online tuning.
    if (!ret) {
    }

    // Step6: Modify graph(Split+Concat/Reduce).
    ModifyGraph(subgraph);

    // Step7: TODO Cache optimizer.

    // Step8: TODO Validity verification.

    // Step9: Create ffts node.
    GenerateFFTSNode(subgraph);
  }

  // Step10: Merge subgraph.
  MergeSubGraph(kernel_graph);
  MS_LOG(INFO) << "[FFTSPlus] End Optimize graph " << kernel_graph->graph_id() << ".";
}
}  // namespace opt
}  // namespace mindspore
