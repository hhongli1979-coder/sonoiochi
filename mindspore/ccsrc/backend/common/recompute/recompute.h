/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTEV2_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTEV2_H_

#include <vector>
#include <set>
#include <string>
#include <iostream>
#include "ir/func_graph.h"
#include "ir/anf.h"
#include "mindspore/core/ops/core_ops.h"
#include "include/common/utils/utils.h"
#include "include/common//utils/anfalgo.h"
#include "include/backend/kernel_graph.h"
#include "recompute_node.h"

namespace mindspore {
namespace auto_recompute {
class BACKEND_EXPORT RecomputeV2 {
 private:
  void InitBasicInfo(const session::KernelGraph *graph);
  void InitARNode(const session::KernelGraph *graph);
  void InitARTensor(const session::KernelGraph *graph);
  void InitARInputTensor(const session::KernelGraph *graph);
  void InitCommonNodeInputs(bool is_all_nop_node, const CNodePtr &kernel);
  void InitNodeDependency();
  void MarkNotRecomputeNode();
  void CalMaxTholdMemory(const session::KernelGraph *graph);
  bool RecomputeNeeded();
  std::vector<size_t> GetKernelInferOutputSizeList(const CNodePtr &kernel);
  //
  void FindMinIndex(std::set<size_t> &max_graph, std::set<size_t> &new_ckpt_set);
  void FindMaxRange(std::set<size_t> &ckpt_set, std::set<size_t> &native_set, std::set<size_t> &max_graph);
  size_t GetCkptSize(std::set<size_t> &ckpt_set);

  //
  bool DoRecompute();
  std::vector<std::vector<size_t>> GetRanges();
  // for pipeline
  bool SelectRecomputeNode(size_t start, size_t boundary, size_t end);
  bool SplitToProperSeg(std::set<size_t> &ckpt_set, std::set<size_t> &native_set);
  void FindMinCut(std::set<size_t> &max_graph, std::set<size_t> &min_cut);
  void GetMaxSubGraph(std::set<size_t> &native_set, std::set<size_t> &max_recomputed_sub_graph, bool input,
                      bool output);
  void GetAllSubGraph(std::vector<std::set<size_t>> &origin_graphs, std::set<size_t> &native_set);
  size_t FindOptIndex(std::set<size_t> &ckpt_set, std::vector<std::set<size_t>> &origin_graphs, size_t graph_id);
  std::pair<size_t, size_t> CurrentPeak(std::set<size_t> &ckpt_set, std::vector<std::set<size_t>> &origin_graphs);

 public:
  bool Run(const KernelGraphPtr &kernel_graph);

 private:
  size_t memory_budget_ = 0;
  std::vector<ARNodePtr> cnode_list_;
  mindspore::HashMap<void *, std::vector<ARNodePtr>> nodes_map_;
};
}  // namespace auto_recompute
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTEV2_H_
