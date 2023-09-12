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
#include "include/backend/distributed/mode/inter_process_edge.h"
#include "include/backend/distributed/mode/p2p_edge.h"

namespace mindspore {
namespace distributed {
const SrcNodeInfo &InterProcessEdge::GetSrcNodeInfo() const { return single_src_info_; }

const DstNodeInfo &InterProcessEdge::GetDstNodeInfo() const { return single_dst_info_; }

std::shared_ptr<CommEdgeFactory> CommEdgeFactory::instance() {
  if (instance_ == nullptr) {
    instance_.reset(new (std::nothrow) CommEdgeFactory());
    MS_EXCEPTION_IF_NULL(instance_);
  }
  return instance_;
}

InterProcessEdgePtr CommEdgeFactory::CreateEdge(const SrcNodeInfo &single_src_info,
                                                const DstNodeInfo &single_dst_info) {
  InterProcessEdgePtr result = nullptr;

  // Create InterProcessEdge object according to device-to-device correspondence.
  const DistLabelPtr src_label = single_src_info.src_label;
  MS_EXCEPTION_IF_NULL(src_label);
  uint32_t src_proc_num = src_label->AssignedProcNum();
  const DistLabelPtr dst_label = single_dst_info.dst_label;
  MS_EXCEPTION_IF_NULL(dst_label);
  uint32_t dst_proc_num = dst_label->AssignedProcNum();
  if (src_proc_num == dst_proc_num) {
    // If process number is same, create P2P edge.
    result = std::make_shared<P2PEdge>(single_src_info, single_dst_info);
    MS_EXCEPTION_IF_NULL(result);
  } else {
    MS_LOG(EXCEPTION) << "Src process number is " << src_proc_num << ", dst process number is " << dst_proc_num
                      << ". This is not supported yet.";
  }

  // Create communication informations and operators.
  result->BuildCommInfo();
  return result;
}

InterProcessEdgePtr CommEdgeFactory::CreateOneToOneEdge(const SrcNodeInfo &single_src_info,
                                                        const DstNodeInfo &single_dst_info) {
  return nullptr;
}

InterProcessEdgePtr CommEdgeFactory::CreateOneToManyEdge(const SrcNodeInfo &single_src_info,
                                                         const DstInfoList &multi_dst_infos) {
  return nullptr;
}

InterProcessEdgePtr CommEdgeFactory::CreateManyToOneEdge(const SrcInfoList &multi_src_infos,
                                                         const DstNodeInfo &single_dst_info) {
  return nullptr;
}

InterProcessEdgePtr CommEdgeFactory::CreateManyToManyEdge(const SrcInfoList &multi_src_infos,
                                                          const DstInfoList &multi_dst_infos) {
  return nullptr;
}
}  // namespace distributed
}  // namespace mindspore
