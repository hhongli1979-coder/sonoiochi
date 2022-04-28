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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTSPLUS_GRAPH_OPTIMIZER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTSPLUS_GRAPH_OPTIMIZER_H_
#include <vector>
#include "utils/hash_map.h"
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"

namespace mindspore {
namespace opt {
class FFTSPlusGraphOptimizer {
 public:
  FFTSPlusGraphOptimizer() = default;
  ~FFTSPlusGraphOptimizer() = default;

  // TODO Set Soc Info, mode etc.
  void Initialize() {}

  // TODO
  void Finalize() {}

  // FFTS Plus optimize graph main method.
  void OptimizeGraph(const KernelGraphPtr &kernel_graph);

 private:
  HashMap<int64_t, AnfNodePtrList> GetScopeNodes(const KernelGraphPtr &graph);

  void PrePartitionGraph(const KernelGraphPtr &graph, std::vector<KernelGraphPtr> *sub_graphs);

  bool KnowledgeLibQuery(const KernelGraphPtr &graph);

  void VerifyPreProcess(const KernelGraphPtr &graph);

  void ModifyGraph(const KernelGraphPtr &graph);

  void GenerateFFTSNode(const KernelGraphPtr &graph);

  void MergeSubGraph(const KernelGraphPtr &graph);

  HashMap<size_t, FFTSKnowledgeLibPtr> ffts_knowledge_libs_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTSPLUS_GRAPH_OPTIMIZER_H_