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

#ifndef MINDSPORE_CCSRC_DISTRIBUTED_INTER_PROCESS_EDGE_H_
#define MINDSPORE_CCSRC_DISTRIBUTED_INTER_PROCESS_EDGE_H_

#include <string>
#include <vector>
#include <memory>
#include "ir/func_graph.h"
#include "include/backend/distributed/constants.h"
#include "include/backend/distributed/mode/distributed_label.h"

namespace mindspore {
namespace distributed {
// Connection type of communication. Refer to collective communication primitives.
enum class ConnectionType {
  kOneToOne,
  kOneToMany,
  kManyToOne,
  kManyToMany,
};

// Inter-process communication edges have different types depending on input and user node types.
// For example a connection in the graph like: MatMul->Add, the inter-process edge type is simply tensor transmission.
// But a connection like AssignAdd->UpdateState, its a controlling edge and we just send a tensor with shape [1] to
// represent this semantics.
enum class EdgeType {
  kDataTrans = 0,   // Simply sends one node's output to the remote.
  kSideEffectSync,  // Synchronize parameters after node with side-effect is executed.
  kControl,         // Sends a dummy tensor with shape [1] to the remote.
};

// Single source node info of one edge. It describes this source node with distributed label, output index, etc.
struct SrcNodeInfo {
  // Source node and the index of output that will be sent to remote. Normally the output index is 0.
  AnfNodePtr src_node;
  size_t src_output_idx;

  // The distributed label of source node.
  DistLabelPtr src_label;
};
using SrcInfoList = std::vector<SrcNodeInfo>;

// Single destination node info of one edge. It describes this destination node with distributed label, input index,
// etc.
struct DstNodeInfo {
  // destination node and the index of input that takes remote data.
  AnfNodePtr dst_node;

  // The input index starts from 1, which means the first value node input is included.
  size_t dst_input_idx;

  // The distributed label of destination node.
  DistLabelPtr dst_label;
};
using DstInfoList = std::vector<DstNodeInfo>;

// InterProcessEdge is a base class that denotes the communication edge info between MindSpore processes.
// One edge could be collective or p2p communication to complete data transmission.
class InterProcessEdge {
 public:
  InterProcessEdge() = default;
  virtual ~InterProcessEdge() { fg_ = nullptr; }

  // Create communication informations for this edge, including communication ops, type, etc.
  // This is the core step of for distributed DAG building and is called by CommEdgeFactory::CreateEdge.
  virtual void BuildCommInfo() = 0;

  // Do splitting only if dst nodes are on this process, otherwise, do nothing.
  virtual void SplitEdge(const DistLabelPtr &this_proc_label) = 0;

  // For an inter-process edge, communication operators as data source may have no user node in this graph. So we need
  // to add extra dependency for these nodes in the caller.
  virtual AnfNodePtrList SrcCommOps() = 0;
  virtual AnfNodePtrList DstCommOps() = 0;

  // Return src and dst node infos.
  virtual const SrcNodeInfo &GetSrcNodeInfo() const;
  virtual const DstNodeInfo &GetDstNodeInfo() const;

  virtual std::string ToString() const = 0;

 protected:
  // The graph that this edge's peer nodes originally located on.
  FuncGraphPtr fg_{nullptr};

  // The connection type of communication edge. Please refer to enum class 'ConnectionType' for detailed description.
  ConnectionType conn_type_{ConnectionType::kOneToOne};

  // The semantics of this communication edge. Please refer to enum class 'EdgeType' for detailed description.
  EdgeType edge_type_{EdgeType::kDataTrans};

  // For different subclasses, they may use only some of these variables.
  // For example, P2P edge only uses single_src_info_ and single_dst_info_ because only two peer nodes are involved.
  // Single src and dst node informations.
  SrcNodeInfo single_src_info_;
  DstNodeInfo single_dst_info_;
  // Multiple src and dst informations.
  SrcInfoList multi_src_infos_;
  DstInfoList multi_dst_infos_;
};

using InterProcessEdgePtr = std::shared_ptr<InterProcessEdge>;
using InterProcessEdgePtrList = std::vector<InterProcessEdgePtr>;

// The factory class responsible for creating inter-process edge objects.
class CommEdgeFactory {
 public:
  static std::shared_ptr<CommEdgeFactory> instance();
  ~CommEdgeFactory() = default;

  // The entry method for creating inter-process edge object with specified src and dst node infos.
  InterProcessEdgePtr CreateEdge(const SrcNodeInfo &single_src_info, const DstNodeInfo &single_dst_info);

 private:
  // Create One-to-one communication edge.
  InterProcessEdgePtr CreateOneToOneEdge(const SrcNodeInfo &single_src_info, const DstNodeInfo &single_dst_info);

  // Create One-to-many communication edge.
  InterProcessEdgePtr CreateOneToManyEdge(const SrcNodeInfo &single_src_info, const DstInfoList &multi_dst_infos);

  // Create Many-to-one communication edge.
  InterProcessEdgePtr CreateManyToOneEdge(const SrcInfoList &multi_src_infos, const DstNodeInfo &single_dst_info);

  // Create Many-to-many communication edge.
  InterProcessEdgePtr CreateManyToManyEdge(const SrcInfoList &multi_src_infos, const DstInfoList &multi_dst_infos);

  CommEdgeFactory() = default;
  DISABLE_COPY_AND_ASSIGN(CommEdgeFactory)

  inline static std::shared_ptr<CommEdgeFactory> instance_{nullptr};
};
}  // namespace distributed
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_DISTRIBUTED_INTER_PROCESS_EDGE_H_
