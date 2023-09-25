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

#ifndef MINDSPORE_CCSRC_DISTRIBUTED_GRAPH_INTER_PROCESS_EDGE_H
#define MINDSPORE_CCSRC_DISTRIBUTED_GRAPH_INTER_PROCESS_EDGE_H

#include <vector>
#include "ir/func_graph.h"
#include "distributed/constants.h"
#include "distributed/graph/graph_utils.h"

namespace mindspore {
namespace distributed {
namespace graph {
// The commmunication expression for one source and one destination node.
struct SrcDstInfo {
  SrcDstInfo(const AnfNodePtr &src_node, size_t output_idx, const OperatorLabel &src_op_label,
             const AnfNodePtr &dst_node, size_t input_idx, const OperatorLabel &dst_op_label)
      : src(src_node),
        dst(dst_node),
        src_label(src_op_label),
        src_output_idx(output_idx),
        dst_input_idx(input_idx),
        dst_label(dst_op_label) {}
  // The list of src nodes and dst nodes.
  AnfNodePtr src;
  AnfNodePtr dst;
  // The output and input indices of src node and dst node respectively.
  size_t src_output_idx;
  size_t dst_input_idx;

  // Src and dst nodes' label.
  OperatorLabel src_label;
  OperatorLabel dst_label;

  std::string to_string() const {
    return src_node->fullname_with_scope() + "_" + std::string::to_string(src_output_idx) + "_" +
           src_label.to_string() + "->" + dst_node->fullname_with_scope() + "_" +
           std::string::to_string(dst_input_idx) + "_" + dst_label.to_string();
  }
};

// Correspondence between index of a src/dst pair in an send/recv edge and its one-to-one edge info.
using IndexToSrcDstInfo = std::map<size_t, SrcDstInfo>;

// This class represents the data or control edge between two MindSpore processes.
// One edge could have multiple times of Send/Recv communiction semantics.
// For example, one RpcSend node sends three MatMul's outputs to the peer where one RpcRecv node receives data and gives
// these data to three Relu nodes.
// Origin graph should be like this:
// NodeA-->Node-X-->NodeB.
// After send and recv op is inserted, the graph should be:
// NodeA-->Send-->Recv-->NodeB.

// An inter-process edge consists of these elements:
// 1.Source nodes: Source nodes' outputs should be sent to peer.
// 2.Output indices of source nodes.
// 3.RpcSend node: RpcSend node takes source nodes as inputs and sends their outputs to peer.
// 5.RpcRecv node: RpcRecv node receive the data sent by peer RpcSend node.
// 7.Destination nodes: After data is received, they are given to destination nodes as inputs.
// 6.Input indices of destination nodes.
class InterProcessEdge {
 public:
  explicit InterProcessEdge(const FuncGraphPtr &func_graph, NodeLabels *node_labels,
                            const KernelWithIndex &src_with_output_idx, const KernelWithIndex &dst_with_input_idx)
      : func_graph_(func_graph), node_labels_(node_labels), send_node_(nullptr), recv_node_(nullptr) {
    const AnfNodePtr &src_node = src_with_output_idx.first;
    size_t output_idx = src_with_output_idx.second;
    const AnfNodePtr &dst_node = dst_with_input_idx.first;
    size_t input_idx = dst_with_input_idx.second;
    SrcDstInfo src_dst_info(src_node, output_idx, dst_node, input_idx);
    // Only one SrcDstInfo is in this iter-process edge.
    index_to_src_dst_info_[kIndex0] = src_dst_info;
  }
  explicit InterProcessEdge(const FuncGraphPtr &func_graph, NodeLabels *node_labels,
                            const std::vector<KernelWithIndex> &src_with_output_indices,
                            const std::vector<KernelWithIndex> &dst_with_input_indices)
      : func_graph_(func_graph), node_labels_(node_labels), send_node_(nullptr), recv_node_(nullptr) {
    CheckSrcDstInfoValidation(src_with_output_indices, dst_with_input_indices);
    // After checking validation function, the length of src nodes and dst node should be the same.
    size_t src_dst_pairs_num = src_with_output_indices.size();
    for (size_t i = kIndex0; i < src_dst_pairs_num; i++) {
      const AnfNodePtr &src_node = src_with_output_idx[i].first;
      size_t output_idx = src_with_output_idx[i].second;
      const AnfNodePtr &dst_node = dst_with_input_idx[i].first;
      size_t input_idx = dst_with_input_idx[i].second;
      SrcDstInfo src_dst_info(src_node, output_idx, dst_node, input_idx);
      index_to_src_dst_info_[i] = src_dst_info;
    }
  }
  ~InterProcessEdge() = default;

  // The constructor only set the src and dst info.
  // Caller must call this method to Create RpcSend and RpcRecv nodes.
  void GenerateSendRecvPair();

 private:
  void InitSrcDstInfo(const KernelWithIndex &src_with_output_idx, const KernelWithIndex &dst_with_input_idx);
  void InitSrcDstInfo(const std::vector<KernelWithIndex> &src_with_output_indices,
                      const std::vector<KernelWithIndex> &dst_with_input_indices);
  // Check the inputs of this inter-process edge is valid. Like the
  void CheckSrcDstInfoValidation(const std::vector<KernelWithIndex> &src_with_output_indices,
                                 const std::vector<KernelWithIndex> &dst_with_input_indices);

  FuncGraphPtr func_graph_;

  // The node label set by caller. It could be modified by DistributedExecutionMode.
  NodeLabels *node_labels_;

  // Correspondence between index of a src/dst pair in this inter-porcess edge and its one-to-one edge info.
  IndexToSrcDstInfo index_to_src_dst_info_;

  // RpcSend and RpcRecv nodes.
  CNodePtr send_node_;
  CNodePtr recv_node_;
};
}  // namespace graph
}  // namespace distributed
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_DISTRIBUTED_GRAPH_INTER_PROCESS_EDGE_H
