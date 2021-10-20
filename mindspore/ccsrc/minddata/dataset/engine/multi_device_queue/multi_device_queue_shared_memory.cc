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
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_shared_memory.h"
#include "minddata/dataset/util/path.h"

namespace mindspore {
namespace dataset {
MultiDeviceQueueSharedMemory::MultiDeviceQueueSharedMemory(int32_t port, size_t val_in_GB)
    : val_in_GB_(val_in_GB), port_(port) {
  // We create the shared memory and we will destroy it. All other client just detach only.
  shm_.RemoveResourcesOnExit();
}

MultiDeviceQueueSharedMemory::~MultiDeviceQueueSharedMemory() = default;

Status MultiDeviceQueueSharedMemory::Init() {
  // Generate the ftok using a combination of port.
  int err;
  SharedMemory::shm_key_t shm_key = PortToMultiDeviceQueueFtok(port_, &err);
  if (shm_key == (key_t)-1) {
    std::string errMsg = "Ftok failed with errno " + std::to_string(err);
    RETURN_STATUS_UNEXPECTED(errMsg);
  }
  shm_.SetPublicKey(shm_key);
  int64_t sz = val_in_GB_ * 1073741824L;
  RETURN_IF_NOT_OK(shm_.Create(sz));
  impl_ = std::make_unique<ArenaImpl>(shm_.SharedMemoryBaseAddr(), sz);
  return Status::OK();
}

Status MultiDeviceQueueSharedMemory::CreateArena(std::unique_ptr<MultiDeviceQueueSharedMemory> *out, int32_t port,
                                                 size_t val_in_GB) {
  RETURN_UNEXPECTED_IF_NULL(out);
  auto ba = new (std::nothrow) MultiDeviceQueueSharedMemory(port, val_in_GB);
  if (ba == nullptr) {
    return Status(StatusCode::kMDOutOfMemory);
  }
  RETURN_IF_NOT_OK(ba->Init());
  // Transfer the ownership of this pointer. Any future error in the processing we will have
  // the destructor of *out to deal.
  (*out).reset(ba);
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
