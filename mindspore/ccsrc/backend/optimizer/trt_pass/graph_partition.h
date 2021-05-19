/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_TRT_PASS_GRAPH_PARTITION_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_TRT_PASS_GRAPH_PARTITION_H_

#include <memory>
#include "backend/optimizer/common/optimizer.h"

namespace mindspore {
namespace opt {
enum class NodeType : char {
  kSupport = 0,  // Node could be convert to trt
  kUnSupport,    // Node could not be convert to trt
  kInvalid
};

struct NodeInfo {
  NodeInfo() : topo_index_(0), type_(NodeType::kInvalid), graph_id_(""), final_(false) {}
  explicit NodeInfo(const NodeType &t, const size_t &i) : topo_index_(i), type_(t), graph_id_(""), final_(false) {}

  const size_t topo_index() const { return topo_index_; }
  const NodeType &type() const { return type_; }
  const std::string &graph_id() const { return graph_id_; }
  const bool final() { return final_; }

  size_t topo_index_;
  NodeType type_;
  std::string graph_id_;
  bool final_;
};

class GraphDependency {
 public:
  void AddDenpendency(const string &lhs, const string &rhs) { dependencies_[lhs].insert(rhs); }

  void InheritDenpendency(const string &lhs, const string &rhs) {
    dependencies_[lhs].insert(dependencies_[rhs].begin(), dependencies_[lhs].end());
  }

  bool ExistDenpendency(const string &lhs, const string &rhs) {
    const auto &iter = dependencies_.find(lhs);
    if (iter == dependencies_.end()) {
      return false;
    }

    if (iter->second.count(rhs) == 0) {
      return false;
    }

    return true;
  }

 private:
  std::unordered_map<std::string, std::set<std::string>> dependencies_;
};

class GraphPartition : public Pass {
 public:
  GraphPartition() : Pass("graph_partition") {};
  ~GraphPartition() = default;
  bool Run(const FuncGraphPtr &g);

 private:
  void NewSubGraph(NodeInfo *node_info);
  bool ExistCycleAfterMerge(const AnfNodePtr &node, const std::string &target_graph_id);
  void MergeParentBranchRecursively(const AnfNodePtr &node, const std::string &old_graph_id,
                                    const std::string &new_graph_id);
  bool ClassifyNodes(const FuncGraphPtr &func_graph);
  std::map<const std::string, AnfNodePtrList> SegmentGraph();

  std::unordered_map<AnfNodePtr, NodeInfo> node_annotation_;
  GraphDependency dependency_;

  // std::unordered_map<std::string, AnfNodePtrList> sub_graph_list_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_TRT_PASS_GRAPH_PARTITION_H_