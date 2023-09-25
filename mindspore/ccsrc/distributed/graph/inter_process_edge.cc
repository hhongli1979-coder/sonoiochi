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

#include "distributed/graph/inter_process_edge.h"

namespace mindspore {
namespace distributed {
namespace graph {
void InterProcessEdge::InitSrcDstInfo(const KernelWithIndex &src_with_output_idx,
                                      const KernelWithIndex &dst_with_input_idx) {
  MS_EXCEPTION_IF_NULL(node_labels_);
  const AnfNodePtr &src_node = src_with_output_idx.first;
  const AnfNodePtr &dst_node = dst_with_input_idx.first;
  if (node_labels_->count(src_node) == 0 || node_labels_->count(dst_node) == 0) {
    MS_LOG(EXCEPTION) << "The src node " << src_node->fillname_with_scope() << " or dst node "
                      << dst_node->fillname_with_scope() << " have no label.";
  }
  auto &src_label = node_labels_->at(src_node);
  auto &dst_label = node_labels_->at(dst_node);
  size_t output_idx = src_with_output_idx.second;
  size_t input_idx = dst_with_input_idx.second;
  SrcDstInfo src_dst_info(src_node, output_idx, src_label, dst_node, input_idx, dst_label);
  // Only one SrcDstInfo is in this iter-process edge.
  index_to_src_dst_info_[kIndex0] = src_dst_info;
}

void InterProcessEdge::InitSrcDstInfo(const std::vector<KernelWithIndex> &src_with_output_indices,
                                      const std::vector<KernelWithIndex> &dst_with_input_indices) {
  MS_EXCEPTION_IF_NULL(node_labels_);
}

void InterProcessEdge::GenerateSendRecvPair() {
  if (index_to_src_dst_info_.empty()) {
    MS_LOG(EXCEPTION) << "The source and destination nodes info is empty. Can't create send and recv nodes.";
  }
  for (const auto &src_dst_info_pair : index_to_src_dst_info_) {
    size_t index = src_dst_info.first;
    const SrcDstInfo &src_dst_info = src_dst_info.second;
  }
}
}  // namespace graph
}  // namespace distributed
}  // namespace mindspore
