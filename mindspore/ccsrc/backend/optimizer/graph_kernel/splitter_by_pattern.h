/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_SPLITTER_BY_PATTERN_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_SPLITTER_BY_PATTERN_H_
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "backend/optimizer/graph_kernel/model/lite_graph.h"

namespace mindspore::graphkernel::inner {
using PrimOpPtrList = std::vector<PrimOpPtr>;

class ReachTable {
 public:
  explicit ReachTable(size_t size)
      : alive_(std::vector<bool>(size, true)),
        map_(std::vector<std::vector<bool>>(size, std::vector<bool>(size, false))) {
    for (size_t i = 0; i != size; ++i) {
      map_[i][i] = true;
    }
  }
  bool Reachable(size_t src, size_t dst);
  void Sync(size_t src, size_t dst);
  void Link(bool cond, size_t src, size_t dst);
  void Fuse(size_t src, size_t dst);

 private:
  std::vector<bool> alive_;
  std::vector<std::vector<bool>> map_;
}

using ReachTablePtr = std::shared_ptr<ReachTable>;
using Pattern = ComputeType;
using Relation = ComputeType;
class Area;
using AreaPtr = std::shared_ptr<Area>;
using AreaPtrList = std::vector<AreaPtr>;

enum class AreaMode {
  Basic,
  Composite,
};

class Area {
 public:
  Area(PrimOpPtr init_op, bool is_output, size_t unique_id, const ReachTablePtr &reach_tab)
      : ops_({init_op}),
        is_output_(is_output),
        unique_id_(unique_id),
        tab_(reach_tab),
        pattern_(init_op->compute_type()) {}
  Relation GetRelation(const PrimOpPtr &op, size_t i);
  void LinkInput(const std::unordered_map<PrimOpPtr, AreaPtr> &area_map);
  void LinkOutput();
  void Absorb(const AreaPtr &);
  bool CheckCircle(const AreaPtr &to);
  PrimOpPtr GetDomOp();

 private:
  PrimOpPtrList ops_;
  bool is_output_;
  size_t unique_id_;
  const ReachTablePtr &tab_;
  Pattern pattern_;
  std::unordered_map<AreaPtr, Pattern> in_relations_;
  std::unordered_map<AreaPtr, Pattern> out_relations_;
  PrimOpPtr dom_op_;
}

class GraphSplitByPattern {
 public:
  explicit GraphSplitByPattern(const LiteGraphPtr &graph)
      : enable_recompute_(GraphKernelFlags::GetInstance().enable_recompute_fusion),
        enable_stitch_fusion_(GraphKernelFlags::GetInstance().enable_recompute_fusion),
        reach_tab_(enable_recompute_ ? ReachTable(graph->ops().size() + 1) : ReachTable(graph->ops().size())) {
    std::unordered_set<PrimOpPtr> outputs(graph->GetOutputs().begin(), graph->GetOutputs().end());
    auto ops = graph->ops();
    auto reach_tab_ptr = std::make_shared<ReachTable>(reach_tab_);
    for (size_t i = 0; i < ops.size(); ++i) {
      bool is_output = outputs.count(ops[i]) == 0 ? false : true;
      auto a_ptr = std::make_shared<Area>(Area(ops[i], is_output, i, reach_tab_ptr));
      SetDefaultMode(a_ptr);
      areas_.push_back(a_ptr);
    }
    for (const auto& a : areas_) {
      a->LinkInput(area_map_);
    }
    for (auto it = areas_.crbegin(); it != areas_.crend(); ++it) {
      (*it)->LinkOutput();
    }
  }

  virtual AreaMode GetDefaultMode(const &PrimOpPtr) = 0;
  virtual void SetDefaultMode(const &AreaPtr);
  void SetAreaMap(const PrimOpPtrList &ops, const &AreaPtr);

  AreaPtrList& GetSelectAreas();
  bool IsSelectAreaIn();

  // apply one pattern based selector to select areas and fuse
  bool SinglePatternFuseOnEveryArea(bool (*selector)(const AreaPtr&));
  // apply all selectors to fuse
  void AllPatternsFuseOnEveryArea();

  bool SinglePatternFuseOnRecomArea(bool (*selector)(const AreaPtr&));
  void AllPatternsFuseOnRecomArea();

 private:
  bool enable_recompute_;
  bool enable_stitch_fusion_;
  ReachTable reach_tab_;
  std::unordered_map<PrimOpPtr, AreaPtr> area_map_;
  AreaPtrList areas_;

  AreaPtrList select_areas_;
  bool is_select_area_in_; // return true if select areas is in dom's inputs

  std::vector<PrimOpPtrList> split_plan_;
  std::vector<AreaMode> split_mode_;
}

class GraphSplitGpu : public GraphSplitByPattern {
 public:
  explict GraphSplitGpu(const LiteGraphPtr &graph) : GraphSplitByPattern(graph) {}
  AreaMode GetDefaultMode(const &PrimOpPtr) override;
  // pattern based selector, return true if found select area
  bool Reshape(const AreaPtr&);
  bool ElemwiseDepth(const AreaPtr&);
  bool ElemwiseWidth(const AreaPtr&);
  bool ReduceDepth(const AreaPtr&);
  bool ReduceWidth(const AreaPtr&);
  bool BroadcastDepth(const AreaPtr&);
  bool BroadcastWidth(const AreaPtr&);
  bool StridedSlice(const AreaPtr&);
  bool BroadcastOpaque(const AreaPtr&);
  bool GatherOutput(const AreaPtr&);
  bool ReduceOutput(const AreaPtr&);
  bool Transpose(const AreaPtr&);
}

}  // namespace mindspore::graphkernel::inner
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_SPLITTER_BY_PATTERN_H_
