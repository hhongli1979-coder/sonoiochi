/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "gpu_pynative_stream_mgr.h"

#include "runtime/device/gpu/gpu_stream_assign.h"
#include "runtime/device/gpu/gpu_device_manager.h"

namespace mindspore {
namespace device {
namespace gpu {
GpuPyNativeStreamMgr &GpuPyNativeStreamMgr::GetInstance() {
  static GpuPyNativeStreamMgr instance;
  return instance;
}

void GpuPyNativeStreamMgr::AssignGpuPyNativeStream(const KernelGraphPtr &kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  std::vector<CNodePtr> allreduce_kernels;
  auto execution_kernels = kernel_graph->execution_order();
  for (auto &kernel_node : execution_kernels) {
    std::string kernel_name = AnfAlgo::GetCNodeName(kernel_node);
    if (kernel_name == kAllReduceOpName) {
      allreduce_kernels.emplace_back(kernel_node);
    } else {
      DeviceStream compute_stream = GPUDeviceManager::GetInstance().default_stream();
      MS_EXCEPTION_IF_NULL(compute_stream);
      AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(reinterpret_cast<uintptr_t>(compute_stream)), kernel_node);
    }
  }
  if (!allreduce_kernels.empty()) {
    // Assign new stream for AllReduce
    std::vector<SendRecvPair> send_recv_pairs;
    if (FindAllReduceStreamSwitchPos(kernel_graph, &send_recv_pairs)) {
      for (auto &allreduce_kernel : allreduce_kernels) {
        DeviceStream comm_stream = nullptr;
        GPUDeviceManager::GetInstance().CreateStream(&comm_stream);
        allreduce_stream_map_.try_emplace(allreduce_kernel->fullname_with_scope(), comm_stream);
        AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(reinterpret_cast<uintptr_t>(comm_stream)), allreduce_kernel);
      }
      InsertStreamSwitchNode(kernel_graph, send_recv_pairs);
    } else {
      return;
    }
  }
}
}  // namespace gpu
}  // namespace device
}  // namespace mindspore
