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
#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SEARCH_SHAPE_CALC_OPS_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SEARCH_SHAPE_CALC_OPS_H_

#include <algorithm>
#include <vector>
#include "include/backend/optimizer/pass.h"
#include "backend/common/graph_kernel/core/graph_kernel_cluster.h"

namespace mindspore::graphkernel {
constexpr char FUNC_GRAPH_ATTR_SHAPE_CALC[] = "shape_calc";
class SearchShapeCalcOps : public opt::Pass {
 public:
  SearchShapeCalcOps() : Pass("search_shape_calc_ops") {}
  ~SearchShapeCalcOps() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;

 private:
  void MergeGeneralShapeCalc(const GraphPtr &graph, const IncludeFunc &include_func);
  void MergeShapeCalcForKernelPacket(const GraphPtr &graph);
  std::vector<size_t> FindCandidates(const GraphPtr &graph, size_t base_node_id, const IncludeFunc &include_func);
  void RemoveWildGetitem(const GraphPtr &graph, std::vector<size_t> *candidates);
  AnfNodePtrList nodes_;
  HashMap<AnfNodePtr, size_t> node_idx_map_;
};
}  // namespace mindspore::graphkernel
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SEARCH_SHAPE_CALC_OPS_H_
