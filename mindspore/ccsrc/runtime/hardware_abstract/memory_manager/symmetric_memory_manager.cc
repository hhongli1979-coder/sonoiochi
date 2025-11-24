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

#include "include/runtime/hardware_abstract/memory_manager/symmetric_memory_manager.h"

#include <functional>
#include <string>

#include "include/utils/common.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
constexpr uint64_t kShmemSize = 1024 * 1024 * 1024;
constexpr char kShmemIpPort[] = "tcp://127.0.0.1:8766";

SymmetricMemoryManager::SymmetricMemoryManager() {
}

void *SymmetricMemoryManager::AllocDeviceMemory(size_t size) {
  // lazy load shmem
  if(!shmem_handle_) {
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
    if (device_name != kAscendDevice) {
      MS_LOG(EXCEPTION) << "SymmetricMemoryManager only support Ascend device, but got device type: " << device_name;
    }
    shmem_handle_ = std::make_shared<ShmemHandle>();
    shmem_handle_->LoadShmem();
    auto rank_id = common::EnvHelper::GetInstance()->GetEnv("RANK_ID");
    auto rank_size = common::EnvHelper::GetInstance()->GetEnv("RANK_SIZE");
    if (rank_id == nullptr|| rank_size == nullptr) {
      MS_LOG(EXCEPTION) << "RANK_ID or RANK_SIZE is empty";
    }
    int rank_id_int = std::stoi(rank_id);
    int rank_size_int = std::stoi(rank_size);
    uint64_t shmem_size_int = kShmemSize;
    std::string shmem_size_str = common::GetEnv("MS_SHMEM_HEAP_SIZE");
    if (!shmem_size_str.empty()) {
      MS_LOG(WARNING) << "Manually set SHMEM heap size to " << shmem_size_str << " bytes";
      shmem_size_int = std::stoull(shmem_size_str);
    }
    shmem_handle_->InitShmem(rank_id_int, rank_size_int, shmem_size_int, kShmemIpPort);
  }
  MS_EXCEPTION_IF_NULL(shmem_handle_);
  return shmem_handle_->Malloc(size);
}

void SymmetricMemoryManager::FreeDeviceMemory(void *ptr) {
  MS_EXCEPTION_IF_NULL(shmem_handle_);
  shmem_handle_->Free(ptr);
}

void SymmetricMemoryManager::Finalize() {
  if (shmem_handle_ == nullptr) {
    return;
  }
  shmem_handle_->Finalize();
}

}  // namespace device
}  // namespace mindspore
