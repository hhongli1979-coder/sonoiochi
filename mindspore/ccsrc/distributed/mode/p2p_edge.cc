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

#include <string>
#include <vector>
#include <memory>
#include "include/backend/distributed/mode/p2p_edge.h"
#include "include/backend/distributed/graph/utils.h"

namespace mindspore {
namespace distributed {
P2PEdge::P2PEdge(const SrcNodeInfo &single_src_info, const DstNodeInfo &single_dst_info)
    : send_node_(nullptr), recv_node_(nullptr) {
  fg_ = single_dst_info.dst_node->func_graph();
  single_src_info_ = single_src_info;
  single_dst_info_ = single_dst_info;
}

void P2PEdge::BuildCommInfo() {
  send_node_ = CreateP2PSendNode(fg_, single_src_info_, single_dst_info_);
  MS_EXCEPTION_IF_NULL(send_node_);
  recv_node_ = CreateP2PRecvNode(fg_, single_src_info_, single_dst_info_);
  MS_EXCEPTION_IF_NULL(recv_node_);

  MS_LOG(INFO) << "Done building communication ops for src: " << single_src_info_.src_node->DebugString()
               << " to dst: " << single_dst_info_.dst_node->DebugString()
               << ". Send node: " << send_node_->DebugString() << ". Recv node: " << recv_node_->DebugString();

  SetSendNodeAttr();
  SetRecvNodeAttr();

  conn_type_ = ConnectionType::kOneToOne;
  if (IsPrimitiveCNode(single_src_info_.src_node, prim::kPrimUpdateState)) {
    edge_type_ = EdgeType::kControl;
  }
}

void P2PEdge::SplitEdge(const DistLabelPtr &this_proc_label) {
  MS_EXCEPTION_IF_NULL(fg_);
  MS_EXCEPTION_IF_NULL(this_proc_label);
  if (LabelFactory::instance()->IsSameLabel(single_dst_info_.dst_label, this_proc_label)) {
    size_t input_index = single_dst_info_.dst_input_idx;
    const AnfNodePtr &dst_node = single_dst_info_.dst_node;
    MS_EXCEPTION_IF_NULL(dst_node);
    fg_->manager()->SetEdge(dst_node, input_index, recv_node_);
  }
}

AnfNodePtrList P2PEdge::SrcCommOps() { return {send_node_}; }

AnfNodePtrList P2PEdge::DstCommOps() { return {recv_node_}; }

std::string P2PEdge::ToString() const {
  return single_src_info_.src_node->fullname_with_scope() + "_" + single_src_info_.src_label->ToString() + "->" +
         single_dst_info_.dst_node->fullname_with_scope() + "_" + single_dst_info_.dst_label->ToString();
}

void P2PEdge::SetSendNodeAttr() {
  common::AnfAlgo::SetNodeAttr(kAttrInterProcessEdgeNames, MakeValue(ToString()), send_node_);
  common::AnfAlgo::SetNodeAttr(kAttrPrimitiveTarget, MakeValue("CPU"), send_node_);
}

void P2PEdge::SetRecvNodeAttr() {
  common::AnfAlgo::SetNodeAttr(kAttrInterProcessEdgeNames, MakeValue(ToString()), recv_node_);
  common::AnfAlgo::SetNodeAttr(kAttrPrimitiveTarget, MakeValue("CPU"), recv_node_);
  // Must set recv node with side-effect flag so it will not be optimized out.
  common::AnfAlgo::SetNodeAttr(GRAPH_FLAG_SIDE_EFFECT_MEM, MakeValue(true), recv_node_);
}
}  // namespace distributed
}  // namespace mindspore
