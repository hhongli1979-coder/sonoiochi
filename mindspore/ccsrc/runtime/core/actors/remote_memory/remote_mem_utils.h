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

#ifndef MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_REMOTE_MEM_UTILS_H_
#define MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_REMOTE_MEM_UTILS_H_

namespace mindspore {
namespace runtime {
enum RemoteMemEventType {
  kDeviceToHost,
  kHostToDevice,
  kRecordEvent,
  kWaitEvent,
  kRecordWaitPairEvent,
  KEventEnd,
};

struct RemoteAction {
  RemoteMemEventType event_type;
  kernel::KernelTensorPtr kernel_tensor;
  uint32_t src_stream_id;
  uint32_t dst_stream_id;

  RemoteAction(RemoteMemEventType type, kernel::KernelTensorPtr tensor = nullptr, uint32_t src = UINT32_MAX,
               uint32_t dst = UINT32_MAX)
      : event_type(type), kernel_tensor(std::move(tensor)), src_stream_id(src), dst_stream_id(dst) {}
};

using RemoteActionPtr = std::shared_ptr<RemoteAction>;
using RemoteActionPtrList = std::vector<RemoteActionPtr>;
using KernelTensorPtrList = std::vector<kernel::KernelTensorPtr>;
using KernelTensorPtrPair = std::pair<kernel::KernelTensorPtr, kernel::KernelTensorPtr>;
using KernelTensorPtrPairList = std::vector<KernelTensorPtrPair>;

}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_REMOTE_MEM_UTILS_H_
