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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_FFTS_PLUS_GRAPH_OPTIMIZER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_FFTS_PLUS_GRAPH_OPTIMIZER_H_

#include <vector>
#include <memory>
#include <utility>
#include <string>
#include "utils/hash_map.h"
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/pgm.h"
#include "plugin/device/ascend/optimizer/ffts_plus/cut_plan/ffts_cut_plan.h"

namespace mindspore {
namespace opt {
class FFTSPlusGraphOptimizer {
 public:
  FFTSPlusGraphOptimizer() = default;
  ~FFTSPlusGraphOptimizer() = default;

  // TODO(ffts): Set Soc Info, mode etc.
  void Initialize() {}

  // TODO(ffts):
  void Finalize() {}

  // FFTS Plus optimize graph main method.
  void OptimizeGraph(const KernelGraphPtr &kernel_graph);

 private:
  void OptimizeSubGraph(const KernelGraphPtr &subgraph);

  HashMap<int64_t, AnfNodePtrList> GetScopeNodes(const KernelGraphPtr &graph);

  bool QueryKnowledgeLib(const KernelGraphPtr &graph);

  void FilterAndGenerateCutPlan(const KernelGraphPtr &graph);

  void UpdateKonwledgeLibByCutPlan(const KernelGraphPtr &graph);

  void OnlineTuning(const KernelGraphPtr &graph);

  void ModifyGraph(const KernelGraphPtr &graph);

  void GenerateFFTSNode(const KernelGraphPtr &graph);

  bool CheckCutInfoValid(const KernelGraphPtr &graph);

  std::mutex mutex_;
  HashMap<size_t, FFTSKnowledgeLibPtr> ffts_knowledge_libs_;
  pgm::Pgm pgm_;
  HashMap<size_t, FFTSCutPlanInfo> ffts_valid_cut_plans_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_FFTS_PLUS_GRAPH_OPTIMIZER_H_
