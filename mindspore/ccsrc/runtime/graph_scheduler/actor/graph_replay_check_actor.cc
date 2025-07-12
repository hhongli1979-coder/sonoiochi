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

#include "runtime/graph_scheduler/actor/graph_replay_check_actor.h"
#include "runtime/graph_scheduler/graph_capture/graph_capture_manager.h"

namespace mindspore {
namespace runtime {
std::shared_ptr<GraphReplayCheckActor> &GraphReplayCheckActor::GetInstance() {
  static std::shared_ptr<GraphReplayCheckActor> instance =
    std::shared_ptr<GraphReplayCheckActor>(new GraphReplayCheckActor());
  return instance;
}

void GraphReplayCheckActor::Initialize() {
  Async(this->GetAID(), &GraphReplayCheckActor::GetThreadId);
  Wait();
}

void GraphReplayCheckActor::CheckWeightAndKVCacheNotChange(size_t stream_id) {
  const auto &weight_kv_addrs = GraphCaptureManager::GetInstance().weight_kv_addrs;
  for (const auto &weight_kv_addr : weight_kv_addrs) {
    auto old_kernel_tensor = std::get<kIndex0>(weight_kv_addr.second);
    auto outer_idx = std::get<kIndex1>(weight_kv_addr.second);
    auto kernel_actor = std::get<kIndex2>(weight_kv_addr.second);
    auto kernel_tensor =
      FetchParameter({weight_kv_addr.first, outer_idx}, kernel_actor->GetAID(), true, stream_id, false);
    if (kernel_tensor->GetSize() != old_kernel_tensor->GetSize() ||
        kernel_tensor->device_ptr() != old_kernel_tensor->device_ptr() ||
        kernel_tensor->GetShape() != old_kernel_tensor->GetShape()) {
      MS_LOG(EXCEPTION) << "KV or Weight device address has changed!!!";
    }
  }
}

void GraphReplayCheckActor::Wait() {
  // To prevent deadlocks, you cannot wait again inside the processing of all messages received by this actor.
  if (thread_id_ == std::this_thread::get_id()) {
    return;
  }
  MS_VLOG(VL_RUNTIME_FRAMEWORK_KERNEL) << "Begin wait kernel infer finish";
  ProfilerRecorder profiler(ProfilerModule::kRuntime, ProfilerEvent::kWaitKernelsInferFinish, GetAID().Name());
  Future<bool> f = Async(this->GetAID(), &GraphReplayCheckActor::OnTaskFinish);
  f.Wait();
  MS_VLOG(VL_RUNTIME_FRAMEWORK_KERNEL) << "End wait kernel infer finish";
}

Future<bool> GraphReplayCheckActor::OnTaskFinish() { return Future<bool>(true); }
}  // namespace runtime
}  // namespace mindspore
