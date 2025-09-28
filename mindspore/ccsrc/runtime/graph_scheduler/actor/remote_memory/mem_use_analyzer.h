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

#ifndef MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_MEM_USE_ANALYZER_ACTOR_H_
#define MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_MEM_USE_ANALYZER_ACTOR_H_

#include <memory>
#include <unordered_map>

#include "runtime/graph_scheduler/actor/kernel_runner.h"
#include "runtime/graph_scheduler/actor/super_kernel_actor.h"
#include "runtime/graph_scheduler/actor/remote_memory/mem_counted_cache.h"
#include "runtime/graph_scheduler/actor/remote_memory/remote_mem_utils.h"

namespace mindspore {
namespace runtime {
using namespace mindspore::kernel;

class MemUseAnalyzer {
 public:
  MemUseAnalyzer(const MemUseAnalyzer &) = delete;
  MemUseAnalyzer &operator=(const MemUseAnalyzer &) = delete;
  ~MemUseAnalyzer() = default;

  static MemUseAnalyzer &GetInstance() {
    static MemUseAnalyzer instance;
    return instance;
  }

  void InitGraphInfo(SuperKernelActor *super_actor);

  void LaunchTaskBefore(KernelRunner *kernel_actor, const device::DeviceContext *device_context);

  void LaunchTaskAfter(KernelRunner *kernel_actor, const device::DeviceContext *device_context);

  size_t GetCopyToHostStreamId() { return copy_out_stream_id_; }

  size_t GetCopyToDeviceStreamId() { return copy_in_stream_id_; }

  void SetCopyToHostStreamId(size_t copy_out_stream_id) { copy_out_stream_id_ = copy_out_stream_id; }

  void SetCopyToDeviceStreamId(size_t copy_in_stream_id) { copy_in_stream_id_ = copy_in_stream_id; }

  device::CallbackFunc CopyDataCallBackFunc(const KernelTensorPtr &kernel_tensor) {
    device::CallbackFunc callback_func = [kernel_tensor]() {
      MemCountedCache::GetInstance().UpdateTensorStatus(kernel_tensor, RemoteMemEventType::kDeviceToHost);
      MS_LOG(ERROR) << "I am finished";
    };
    return callback_func;
  }

  void ClearGraphInfo(SuperKernelActor *super_actor);

 private:
  MemUseAnalyzer() {};

  std::vector<std::pair<KernelTensorPtr, size_t>> GetKernelTensorUserInfo(KernelRunner *kernel_actor,
                                                                          bool need_output = false);
  void UpdateCopyKernelTensors(const KernelTensorPtrPairList &kernel_tensors_pair);

  SuperKernelActor *super_actor_;
  std::unordered_map<KernelTensorPtr, std::pair<size_t, std::queue<size_t>>> kernel_actor_info_;
  // Stream id for CopyToHost
  size_t copy_out_stream_id_ = SIZE_MAX;
  // Stream id for CopyToDevice
  size_t copy_in_stream_id_ = SIZE_MAX;
};

}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_MEM_USE_ANALYZER_ACTOR_H_
