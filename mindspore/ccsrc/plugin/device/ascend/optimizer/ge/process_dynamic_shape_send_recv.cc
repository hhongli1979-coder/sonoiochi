/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include "plugin/device/ascend/optimizer/ge/process_dynamic_shape_send_recv.h"
#include "include/common/utils/utils.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/parallel_context.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "include/backend/distributed/collective/collective_manager.h"
#include "plugin/device/ascend/hal/hardware/ascend_collective_comm/ascend_collective_comm_lib.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace opt {
void *ProcessDynamicShapeForSendRecv::CreateCommForDSSendRecv() {
  // Create HCCL communicator with global rank list for dynamic shape P2P operations.
  uint32_t rank_size = distributed::collective::CollectiveManager::instance()->global_rank_size();
  std::vector<uint32_t> rank_list(rank_size);
  std::iota(rank_list.begin(), rank_list.end(), 0);
  MS_LOG(INFO) << "Start create communicator for dynamic shape send/recv.";

  // Record HCCL_BUFFSIZE set by user if it has value. Reset after communicator is initialized.
  std::string orig_buffsize = common::GetEnv("HCCL_BUFFSIZE");
  common::SetEnv("HCCL_BUFFSIZE", "2");
  (void)distributed::collective::CollectiveManager::instance()->CreateCommunicationGroup("send_recv_pp", rank_list);
  common::SetEnv("HCCL_BUFFSIZE", orig_buffsize.c_str());
  return device::ascend::AscendCollectiveCommLib::GetInstance().HcclCommunicator("send_recv_pp");
}

void *ProcessDynamicShapeForSendRecv::CreateStreamForDsSendRecv() {
  size_t ds_send_recv_stream_id;
  device::ascend::AscendStreamMng::GetInstance().CreateStream(&ds_send_recv_stream_id);
  MS_LOG(INFO) << "Create dynamic shape send/recv stream, stream id: " << ds_send_recv_stream_id;
  auto ds_send_recv_stream = device::ascend::AscendStreamMng::GetInstance().GetStream(ds_send_recv_stream_id);
  MS_EXCEPTION_IF_NULL(ds_send_recv_stream);
  return ds_send_recv_stream;
}

bool ProcessDynamicShapeForSendRecv::Run(const FuncGraphPtr &graph) {
  if (!common::GetEnv(kSimulationLevel).empty()) {
    return false;
  }

  MS_EXCEPTION_IF_NULL(graph);
  bool has_dynamic_send_recv = false;

  AnfNodePtrList node_list = TopoSort(graph->get_return());
  AnfNodePtrList ds_p2p_op_list = {};
  for (auto &node : node_list) {
    if (node != nullptr && node->isa<CNode>()) {
      if (common::AnfAlgo::GetCNodeName(node) == kSendOpName || common::AnfAlgo::GetCNodeName(node) == kReceiveOpName) {
        if (common::AnfAlgo::IsDynamicShape(node)) {
          ds_p2p_op_list.emplace_back(node);
          has_dynamic_send_recv = true;
        }
      }
    }
  }
  // Only run the pass if there's dynamic send/recv ops.
  if (!has_dynamic_send_recv) {
    return false;
  }
  // For dynamic shape send/recv, we need to assin two kinds of device resources for them:
  // 1. An extra communicator specially created for send/recv kernels to exchange tensor's shape info.
  // 2. Independent stream for this communicator to avoid communication deadlock.
  // These device resources will be set to hccl kernelmods.
  auto comm = CreateCommForDSSendRecv();
  MS_EXCEPTION_IF_NULL(comm);
  auto stream = CreateStreamForDsSendRecv();
  MS_EXCEPTION_IF_NULL(stream);

  for (const auto &p2p_node : ds_p2p_op_list) {
    common::AnfAlgo::SetNodeAttr("ds_p2p_comm", MakeValue<int64_t>(reinterpret_cast<int64_t>(comm)),
                                 p2p_node->cast<CNodePtr>());
    common::AnfAlgo::SetNodeAttr("ds_p2p_stream", MakeValue<int64_t>(reinterpret_cast<int64_t>(stream)),
                                 p2p_node->cast<CNodePtr>());
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
