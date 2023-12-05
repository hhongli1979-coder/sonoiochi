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

#ifndef MINDSPORE_CCSRC_DISTRIBUTED_EXECUTION_MODE_H_
#define MINDSPORE_CCSRC_DISTRIBUTED_EXECUTION_MODE_H_

#include <string>
#include <vector>
#include <memory>
#include "include/backend/distributed/mode/distributed_label.h"
#include "include/backend/distributed/mode/inter_process_edge.h"

namespace mindspore {
namespace distributed {
// Base class for different execution modes. DistributedExecutionMode helps build distributed DAG and prepares for
// graphs partitioning. It encapsulates communication operator creation and fusion, pre and post graph building, etc.
class DistributedExecutionMode {
 public:
  explicit DistributedExecutionMode(const FuncGraphPtr &fg, uint32_t rank_id, const std::string &role);
  virtual ~DistributedExecutionMode();

  // Dye nodes and graphs with distributed labels. Only nodes/graphs with same labels will be dyed with same colors.
  // Different subclasses could overwrite this method for they may have different types of labels.
  virtual GraphPartitionLabels Dye();

  // Prebuild graph before distributed graph partitioning.
  // Before common graph partitioning process, developer may also want to add/delete some nodes from the graph, or apply
  // some other optimization. This step is customized by developer so that they could do some modification to the graph
  // to meet their graph partitioning requirement.
  virtual void PreBuildDistributedGraph() {}

  // Postbuild graph after distributed graph partitioning.
  // Similar to PreBuildDistributedGraph, this method allows developer to customize some operations after common graph
  // partitioning process.
  virtual void PostBuildDistributedGraph() {}

  // Generate communication edges between processes according to distributed labels.
  virtual InterProcessEdgePtrList GenerateInterProcessEdges(const GraphPartitionLabels &dist_labels);

  // Lower communication traffic through operator fusion.
  virtual void DoCommOpFusion(const InterProcessEdgePtrList &edges) { return; }

 protected:
  // Consistency validation for distributed labels on the graph.
  // For example, RankLabel and RankListLabel must not exist at the same time in current version.
  bool CheckGraphLabelValidation();

  // Generate distributed labels for graphs and nodes respectively.
  GraphLabels DyeFuncGraphs();
  NodeLabels DyeNodes();

  // Generate communication edges for single cnode's inputs.
  InterProcessEdgePtrList GenerateEdgesByNodeInputs(const CNodePtr &cnode);

  // Check whether this input should be skipped so it will not be split to other processes.
  bool NeedSkipInput(const CNodePtr &cnode, const AnfNodePtr &input);

  // Root graph and all other sub-graphs.
  FuncGraphPtr root_;
  FuncGraphSet fgs_;

  // Rank id and role of this process. These bound together will be used as label of this process.
  uint32_t rank_id_;
  std::string ms_role_;

  // This graph is based on rank label or rank list label. It's vital to label generating and graph dyeing.
  bool use_rank_label_;
  bool use_rank_list_label_;

  // Default label for those that is not set by user calling 'place'.
  DistLabelPtr default_label_;

  // Labels of graphs and nodes.
  GraphLabels g_labels_;
  NodeLabels n_labels_;

  // All communication edges in distributed DAG.
  InterProcessEdgePtrList comm_edges_;

  // Name of execution mode this process is running.
  std::string name_;
};
using DistributedExecutionModePtr = std::shared_ptr<DistributedExecutionMode>;
}  // namespace distributed
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_DISTRIBUTED_EXECUTION_MODE_H_
