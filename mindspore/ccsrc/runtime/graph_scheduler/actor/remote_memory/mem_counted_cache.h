/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_MEM_COUNTED_CACHE_H_
#define MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_MEM_COUNTED_CACHE_H_

#include <memory>
#include "mindspore/ops/kernel/include/common/kernel_tensor.h"
#include "runtime/graph_scheduler/actor/remote_memory/remote_mem_utils.h"
#include "runtime/hardware/device_context.h"

namespace mindspore {
namespace runtime {
using namespace mindspore::kernel;

class MemCountedCache {
 public:
  MemCountedCache(const MemCountedCache &) = delete;
  MemCountedCache &operator=(const MemCountedCache &) = delete;
  ~MemCountedCache() = default;

  static MemCountedCache &GetInstance() {
    static MemCountedCache instance;
    return instance;
  }

  void SetMaxMemSize(size_t max_mem) { max_mem_ = max_mem; }

  void SetBufferSize(size_t buffer_size) { buffer_size_ = buffer_size; }

  // Check if all inputs in device, if not, insert Wait Events
  // Args:
  //  idx: Current execution index
  //  kernel_tensors: inputs kernel tensors and next user idx(if equal to current execution idx, means this op is the
  //  last user)
  void CheckInputsAvailable(size_t idx, const std::vector<std::pair<KernelTensorPtr, size_t>> &kernel_tensors,
                            const device::DeviceContext *device_context) {}

  // After finish execution, analyze D2H and H2D actions
  // Args:
  //  device_context: device context used to insert events
  //  stream id: current execution stream id
  //  kernel_tensors_info: kernel tensor and next user idx
  // Return:
  //  return copydata pair {orignal_kernel_tenor, new_kernel_tensor}
  KernelTensorPtrPairList ProcessOutput(const device::DeviceContext *device_context, uint32_t stream_id, size_t idx,
                                        const std::vector<std::pair<KernelTensorPtr, size_t>> &kernel_tensors_info) {
    return {};
  }

  // Update tensor after copy task
  // Args:
  //  kernel_tensor: kernel tensor need refresh info
  //  event_type: which task finished
  void UpdateTensorStatus(const KernelTensorPtr &kernel_tensor, RemoteMemEventType event_type) {
    MS_LOG(ERROR) << "Need updatate kernel_tensor: " << kernel_tensor->ToString();
  }

  void ClearMCCInstance() {}

 private:
  MemCountedCache() {};
  size_t GetAvailableMemSize();

  size_t max_mem_;
  size_t buffer_size_;
};

}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_MEM_COUNTED_CACHE_H_
