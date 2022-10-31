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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_PARTITION_GRAPH_PARTITION_H
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_PARTITION_GRAPH_PARTITION_H
#include <vector>
#include <list>
#include <set>
#include <string>
#include <memory>
#include <unordered_map>
#include <utility>
#include "backend/common/session/kernel_graph.h"

namespace mindspore {
namespace opt {
using ClusterSet = std::set<size_t>;
using NodeList = std::list<AnfNodePtr>;
using NodeToNodeMap = std::unordered_map<AnfNodePtr, AnfNodePtr>;
enum ClusterType { ANY = 0, DATA, FFTS_PLUS_SUPPORTED, FFTS_PLUS_UNSUPPORTED };

class Cluster {
 public:
  size_t index_;
  ClusterSet in_cluster_;
  ClusterSet out_cluster_;
  NodeList node_list_;
  ClusterType cluster_type_;
  explicit Cluster(size_t index, ClusterType cluster_type) : index_(index), cluster_type_(std::move(cluster_type)) {}
  ~Cluster() = default;
};
using ClusterPtr = std::shared_ptr<Cluster>;

class GraphPartition {
 public:
  GraphPartition() = default;
  ~GraphPartition() = default;
  std::vector<KernelGraphPtr> Partition(const KernelGraphPtr &root_graph);
  bool MergeSubGraph(const KernelGraphPtr &root_graph);
  void ReplaceEndInput(const KernelGraphPtr &graph, const AnfNodePtr &new_input, const AnfNodePtr &old_input) const;

 private:
  void Initialize(const KernelGraphPtr &root_graph);
  void MarkCluster(const KernelGraphPtr &root_graph);
  bool IsMergeAble(size_t parent_cluster, size_t child_cluster);
  bool IsMergeAbleByClusterType(ClusterType cluster_type1, ClusterType cluster_type2);
  size_t MergeTwoClusters(size_t cluster1_index, size_t cluster2_index);
  std::vector<KernelGraphPtr> GetFFTSPlusSupportedGraphs();

  void RemoveEdge(size_t parent_cluster_index, size_t child_cluster_index);
  void InsertEdge(size_t parent_cluster_index, size_t child_cluster_index);
  bool HasPath(size_t parent_cluster_index, size_t child_cluster_index, size_t upper);

  void SplitSubGraph(const KernelGraphPtr &root_graph);
  void SetSubGraphInfo(const KernelGraphPtr &root_graph);
  KernelGraphPtr GetOrCreateKernelGraphForCluster(const ClusterPtr &cluster);
  bool AddPlaceHolderEnd(const AnfNodePtr &src_node, const AnfNodePtr &dst_node, size_t input_index);
  bool SetKernelGraphOutput(const ClusterPtr &cluster, const KernelGraphPtr &sub_graph,
                            const KernelGraphPtr &root_graph);

  void RemoveEndPld(const KernelGraphPtr &root_graph);
  void MergeAllNodes(const KernelGraphPtr &root_graph);

  // utils
  ClusterType GetClusterType(const AnfNodePtr &node) const;
  ClusterPtr GetClusterByIndex(size_t index) const;
  ClusterPtr GetClusterByNode(const AnfNodePtr &node) const;
  KernelGraphPtr GetGraphByNode(const AnfNodePtr &node) const;

  // Debug
  void DumpAllGraph(const KernelGraphPtr &root_graph) const;
  std::string DumpCluster(size_t cluster_index) const;
  std::string DumpCluster(const ClusterPtr &cluster) const;
  void PrintAllCluster() const;

  // check
  void CheckCluster(const KernelGraphPtr &root_graph) const;

  struct GraphPartitionInfo {
    NodeToNodeMap end_to_pld_;
    NodeToNodeMap pld_to_end_;
    std::set<KernelGraphPtr> sub_graphs_;                                 // all sub graph(compute) after split graph
    std::unordered_map<ClusterPtr, KernelGraphPtr> cluster_to_subgraph_;  // clusters after mark cluster
    std::unordered_map<AnfNodePtr, KernelGraphPtr> node_to_subgraph_;     // CNode after split graph
    std::unordered_map<AnfNodePtr, FuncGraphPtr> node_to_origin_graph;    // CNode after split graph

    std::unordered_map<size_t, ClusterPtr> clusters_;             // all clusters for root graph nodes
    std::unordered_map<AnfNodePtr, ClusterPtr> node_to_cluster_;  // all nodes for root graph
  };
  GraphPartitionInfo graph_info_;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_PARTITION_H
