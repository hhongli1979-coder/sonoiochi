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

#ifndef GRAPH_PARTITION_H
#define GRAPH_PARTITION_H
#include "backend/common/session/kernel_graph.h"

#include <set>
#include <unordered_map>
#include <utility>

namespace mindspore::opt {
using ClusterSet = std::set<size_t>;
using NodeList = std::list<AnfNodePtr>;
using NodeToNodeMap = std::unordered_map<AnfNodePtr, AnfNodePtr>;

class Cluster {
 public:
  size_t index_;
  ClusterSet in_cluster_;
  ClusterSet out_cluster_;
  NodeList node_list_;
  std::string cluster_type_;
  explicit Cluster(size_t index, std::string cluster_type) : index_(index), cluster_type_(std::move(cluster_type)) {}
  ~Cluster() = default;
};
using ClusterPtr = std::shared_ptr<Cluster>;

class GraphPartition {
 public:
  static GraphPartition &GetInstance() {
    static GraphPartition partition;
    return partition;
  }
  GraphPartition() = default;
  ~GraphPartition() = default;
  bool Partition(const KernelGraphPtr &root_graph);
  bool MergeSubGraph(const KernelGraphPtr &root_graph);
  std::vector<KernelGraphPtr> GetSubComputeGraph(const KernelGraphPtr &root_graph);
  void Clear();

 private:
  void Initialize(const KernelGraphPtr &root_graph);
  void MarkCluster(const KernelGraphPtr &root_graph);
  bool IsMergeAble(size_t parent_cluster, size_t child_cluster);
  bool IsMergeAbleByClusterType(const std::string &cluster_type1, const std::string &cluster_type2);
  size_t MergeTwoClusters(size_t cluster1_index, size_t cluster2_index);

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
  std::string GetClusterType(const AnfNodePtr &node);
  ClusterPtr GetClusterByIndex(size_t index);
  ClusterPtr GetClusterByNode(const AnfNodePtr &node);
  KernelGraphPtr GetGraphByNode(const AnfNodePtr &node);

  // Debug
  void DumpAllGraph(const KernelGraphPtr &root_graph);
  std::string DumpCluster(size_t cluster_index);
  std::string DumpCluster(const ClusterPtr &cluster);
  void PrintAllCluster();

  struct GraphPartitionInfo {
    NodeToNodeMap end_to_pld_;
    NodeToNodeMap pld_to_end_;
    std::set<KernelGraphPtr> sub_graphs_;                                 // all sub graph(compute) after split graph
    std::unordered_map<ClusterPtr, KernelGraphPtr> cluster_to_subgraph_;  // clusters after mark cluster
    std::unordered_map<AnfNodePtr, KernelGraphPtr> node_to_subgraph_;     // CNode after split graph
    std::unordered_map<AnfNodePtr, FuncGraphPtr> node_to_origin_graph;    // CNode after split graph

    std::unordered_map<size_t, ClusterPtr> clusters_;             // all clusters for root graph nodes
    std::unordered_map<AnfNodePtr, ClusterPtr> node_to_cluster_;  // all nodes for root graph

    void Clear() {
      sub_graphs_.clear();
      cluster_to_subgraph_.clear();
      node_to_subgraph_.clear();
      node_to_origin_graph.clear();
      clusters_.clear();
      node_to_cluster_.clear();
      end_to_pld_.clear();
      pld_to_end_.clear();
    }
  };
  // Intermediate information for graph partition and graph merge, so need to clear graph_info_ before each graph
  // partition and graph merge.
  GraphPartitionInfo graph_info_;
  std::map<KernelGraphPtr, std::vector<KernelGraphPtr>> graph_to_sub_compute_graph_;
  std::map<KernelGraphPtr, GraphPartitionInfo> graph_to_graph_partition_info_;
};
}  // namespace mindspore::opt

#endif  // MINDSPORE_PARTITION_H
