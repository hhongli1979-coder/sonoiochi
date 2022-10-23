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

#ifndef MINDSPORE_CCSRC_DISTRIBUTED_GRAPH_GRAPH_SPLITTER_H_
#define MINDSPORE_CCSRC_DISTRIBUTED_GRAPH_GRAPH_SPLITTER_H_

#include <map>
#include <tuple>
#include <utility>
#include <string>
#include <memory>
#include <vector>
#include "distributed/graph/graph_utils.h"
#include "distributed/strategy/distributed_strategy.h"

namespace mindspore {
namespace distributed {
namespace graph {
using distributed::strategy::DistributedStrategy;

// The class is used as an action in pipeline. It will process the graph and split the nodes to each process in the
// cluster.
class GraphSplitter {
 public:
  GraphSplitter(const FuncGraphPtr &func_graph, uint32_t rank_id, const std::string &role);
  ~GraphSplitter();

  // Launch the action.
  void Run();

 private:
  // Dyeing the func_graph according to the split label passed by frontend. Only nodes with the same label will be dyed
  // with the same 'color'.
  void DyeGraph();

  // Create the execution mode.
  void CreateExecutionMode();

  // Traverse all nodes and split these nodes to multiple segments according to the split label.
  std::vector<SplitGraphSegment> GenerateSplitSegments();

  /**
   * @description: Reassign the operator label for 'TupleGetItem' nodes. This is an optimization for nodes with multiple
   * outputs.
   * @return {void}
   */
  void ReassignTupleGetItemNodeLabel();

  /**
   * @description: Recursively visit TupeGetItem nodes and set their labels.
   * @param {CNodePtr} &tuple_get_item_node: The TupeGetItem node.
   * @return {OperatorLabel}: The OperatorLabel of this TupeGetItem node.
   */
  OperatorLabel RecursiveSetTupeGetItemLabel(const CNodePtr &tuple_get_item_node);

  /**
   * @description: Add data-sync node pairs for reference nodes like trainable parameters. These nodes are used to
   * synchronize updates of parameters between nodes.
   * @return {void}
   */
  void ProcessRefNodes();

  /**
   * @description: Add some extra control edges between nodes with different labels to keep the consistency of
   * topo-sort.
   * @return {void}
   */
  void AddExtraControlEdgeAcrossProcess();

  // Generate Send-Recv pairs for the nodes which has different split.
  // Because nodes with different split label from this proccess's with be on another machine, we use Send-Recv pairs to
  // do network communication.
  InterProcessOpEdgesInfo GenerateInterProcessOperators();

  // Eliminate nodes which are on other machine's graphs and add control edges for nodes of this process's graph.
  void SplitGraph(const std::vector<SplitGraphSegment> &segments, const InterProcessOpEdgesInfo &comm_edges);
  void SplitGraph(const FusedInterProcessOpPairMap &fused_inter_process_op_pairs);

  /**
   * @description: Add data-sync nodes for reference nodes. To ensure the control edges, the data-sync nodes should be
   * add to the UpdateState node's input:
   * SideEffectNode(Ref1, Ref2, U)
   *              |             |
   *              |             |
   *              |        DataSyncSrcNode(Ref1, Ref2)
   *              |             |
   *              |        DataSyncDstNode(Ref1, Ref2)
   * UpdateState(U, SideEffectNode, DataSyncDstNode)
   *
   * The topology relationship is shown above: After SideEffectNode is launched and could have updated Ref1 and Ref2,
   * data-sync nodes are inserted and connected to UpdateState node so that nodes after UpdateState will not be launched
   * until the data is synchronized.
   * @param {CNodePtr} &update_state_node: The update state node which is the reference node's user.
   * @param {AnfNodePtrList} &ref_nodes: Reference nodes need to be synchronized.
   * @return {void}
   */
  void AddDataSyncNode(const CNodePtr &side_effect_node, const CNodePtr &update_state_node,
                       const AnfNodePtrList &ref_nodes);

  /**
   * @description: Create data-sync node pairs for the reference node. It may need to be synchronized to multiple
   * processes.
   * @param {CNodePtr} &side_effect_node: The node with side effect using reference node as input.
   * @param {AnfNodePtr} &ref: The reference node.
   * @param {vector<OperatorLabel>} &diff_labels: The operator label list of each process to which the reference node
   * data will be synchronized.
   * @return {DataSyncNodePairList}: The list of data-sync nodes.
   */
  DataSyncNodePairList CreateDataSyncNodes(const CNodePtr &side_effect_node, const AnfNodePtr &ref,
                                           const std::set<OperatorLabel> &diff_labels);

  /**
   * @description: For processes without any indegree, control edge should be connected from process with default label.
   * This is to avoid these processes
   * @return {void}
   */
  void AddControlEdgeForProcessWithoutIndegree();

  /**
   * @description: Create src and dst node of a control edge with the specified src and dst operator labels.
   *              ControlSrc(1.0)
   *                   |
   *                   |
   *              ControlDst()
   * @param {OperatorLabel} &src_label: Control edge src label.
   * @param {OperatorLabel} &dst_label: Control edge dst label.
   * @return {ControlEdgeNodePair}: The nodes pair.
   */
  ControlEdgeNodePair CreateControlEdgeNode(const OperatorLabel &src_label, const OperatorLabel &dst_label);

  /**
   * @description: The data-sync nodes and control-edge nodes should be eliminated at the end of the splitting process.
   * These nodes are just for graph splitting and have no corresponding backend kernels.
   * @return {void}
   */
  void EliminateDataSyncNode();
  void EliminateControlEdgeNode();

  // Split the graph but don't eliminate the nodes so that a global graph ir could be exported.
  void DumpDistributedGraph(const InterProcessOpEdgesInfo &comm_edges);

  // Return the split label of this node. Only CNode is supported for now.
  // If the node has no split label, return the label of this process, which means this node should be in this process's
  // graph.
  OperatorLabel GetSplitLabel(const AnfNodePtr &node);

  // Consider Node-X is the split node. Node-In is Node-X's one input, Node-Out takes Node-X as one input.
  // So the graph should be like this:
  // Node-In-->Node-X-->Node-Out.
  // After send and recv op is inserted, the graph should be:
  // Node-In-->Send-->Recv-->Node-X-->Send-->Recv-->Node-Out.
  // So method GenerateInterProcessOpsForNodeInputs is for generating Send-Recv pair between Node-In and Node-X.
  InterProcessOpEdgesInfo GenerateInterProcessOpsForNodeInputs(const AnfNodePtr &node);

  InterProcessEdgeLabel GenerateEdgeLabel(const AnfNodePtr &src_node, const AnfNodePtr &dst_node) const;

  // Segments will be independent with each other after the graph is cut, so in-degrees and out-degrees of each segment
  // should be connected with control edges in case that the nodes are optimized out.
  std::vector<AnfNodePtr> FindInterProcessInDegree(const std::vector<AnfNodePtr> &nodes,
                                                   const InterProcessOpEdgesInfo &comm_edges);
  std::vector<AnfNodePtr> FindInterProcessOutDegree(const std::vector<AnfNodePtr> &nodes,
                                                    const InterProcessOpEdgesInfo &comm_edges);

  // Generate in and out degrees list of the segments to add dependency between segments.
  InOutDegreeList GenerateInOutDegreeList(const std::vector<SplitGraphSegment> &segments,
                                          const InterProcessOpEdgesInfo &comm_edges);

  // For the segments on this process, dependency edges should be created so that they won't be optimized out.
  void AddDependencyBetweenSegments(const InOutDegreeList &in_out_degree_list);

  // Replace nodes inputs with Recv nodes to eliminate extra nodes not on this process.
  void EliminateExtraNodes(const InterProcessOpEdgesInfo &comm_edges);

  // Replace nodes inputs with Recv nodes.
  void ReplaceOriginNodesWithRecv(const FusedInterProcessOpPairMap &fused_inter_process_op_pairs);

  // Add outputs edges for send nodes so that they won't be optimized out.
  void AddDependencyForSend(const FusedInterProcessOpPairMap &fused_inter_process_op_pairs);

  // Judge whether two nodes have the same distributed label.
  bool IsNodesWithSameLabel(const AnfNodePtr &node1, const AnfNodePtr &node2);

  // Check whether need split distributed graph.
  bool NeedSplitGraph() const;

  // Return whether this node has corresponding label stored in node_labels_.
  bool NodeHasLabel(const AnfNodePtr &node);

  FuncGraphPtr func_graph_;

  // Rank id and node role of this process. They are used to dye graph with different labels, help build split graph,
  // etc.
  uint32_t rank_id_;
  std::string role_;

  // Created according to the execution mode. Used to build the distributed graph.
  distributed::DistExecutionMode mode_;
  std::unique_ptr<DistributedExecutionMode> exec_mode_;

  // The label of this process which consists of its rank and role.
  OperatorLabel this_process_label_;

  // For each mode, there is a default label. Every node in the graph should be launched on the process with this label
  // defaultly unless it has a different split label.
  OperatorLabel default_label_;

  // The map of all nodes in the graph to their distributed split label.
  NodeLabels node_labels_;

  // All labels in the graph.
  std::set<OperatorLabel> all_labels_;

  // Whether need to fuse rpc nodes.
  bool need_fuse_rpc_nodes_;

  // Visited TupleGetItem nodes when recursively setting their labels.
  std::map<AnfNodePtr, bool> visited_tuple_get_item_nodes_;
};
using GraphSplitterPtr = std::shared_ptr<GraphSplitter>;
}  // namespace graph
}  // namespace distributed
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_DISTRIBUTED_GRAPH_GRAPH_SPLITTER_H_
