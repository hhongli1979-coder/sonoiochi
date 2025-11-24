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
#ifndef MINDSPORE_CCSRC_INCLUDE_RUNTIMR_HARDWARE_ABSTRACT_MEMORY_MANAGER_SYMMETRIC_MEMORY_MANAGER_H_
#define MINDSPORE_CCSRC_INCLUDE_RUNTIMR_HARDWARE_ABSTRACT_MEMORY_MANAGER_SYMMETRIC_MEMORY_MANAGER_H_

#include <memory>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "device_address/device_address.h"
#include "runtime/hardware_abstract/memory_manager/shmem/shmem_handle.h"
#include "runtime/hardware_abstract/visible.h"

namespace mindspore {
namespace device {
class RUNTIME_HARDWARE_EXPORT SymmetricMemoryManager {
 public:
  SymmetricMemoryManager();
  ~SymmetricMemoryManager() = default;
  // Device memory
  void *AllocDeviceMemory(size_t size);
  void FreeDeviceMemory(void *ptr);

  void Finalize();

 private:
  struct compare {
    bool operator()(const DeviceAddressPtr &l, const DeviceAddressPtr &r) const { return l->GetSize() < r->GetSize(); }
  };
  ShmemHandlePtr shmem_handle_;
};
using SymmetricMemoryManagerPtr = std::shared_ptr<SymmetricMemoryManager>;
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_INCLUDE_RUNTIMR_HARDWARE_ABSTRACT_MEMORY_MANAGER_SYMMETRIC_MEMORY_MANAGER_H_
