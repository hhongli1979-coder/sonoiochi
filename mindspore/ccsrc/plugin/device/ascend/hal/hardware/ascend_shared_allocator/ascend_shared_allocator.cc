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

#include "plugin/device/ascend/hal/hardware/ascend_shared_allocator/ascend_shared_allocator.h"
#include "plugin/device/ascend/hal/hardware/ascend_device_res_manager.h"
#include "runtime/device/res_manager/hal_res_manager.h"

namespace mindspore {
AscendSharedAllocator &AscendSharedAllocator::getInstance() {
  static AscendSharedAllocator instance;
  return instance;
}

void AscendSharedAllocator::Init() {
  if (initialized_) {
    return;
  }

  const auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  const auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto res_manager =
    device::HalResManager::GetInstance().GetOrCreateResManager({device::DeviceType::kAscend, device_id});
  MS_EXCEPTION_IF_NULL(res_manager);
  res_manager->Initialize();
  const auto mem_manager = res_manager->mem_manager();
  MS_EXCEPTION_IF_NULL(mem_manager);
  mem_manager_ = mem_manager;
  initialized_ = true;
}

void *AscendSharedAllocator::alloc(const size_t size) {
  Init();
  const auto mem_manager = mem_manager_.lock();
  if (mem_manager == nullptr) {
    MS_LOG(EXCEPTION) << "Memory manager has been released.";
  }

  void *ret = mem_manager->MallocMemFromMemPool(size, false, false);
  // mem_manager->GetMemoryPool()->DumpDynamicMemPoolStateInfo();
  std::cout << "Alloc size:" << size << ", ptr:" << ret << std::endl;
  std::cout << "total used size after allocate: " << mem_manager->GetTotalUsedMemStatistics() << std::endl;
  return ret;
}

void AscendSharedAllocator::free(void *ptr) {
  Init();
  const auto mem_manager = mem_manager_.lock();
  if (mem_manager == nullptr) {
    MS_LOG(WARNING) << "Memory manager has been released.";
    return;
  }
  std::cout << "total used size before free: " << mem_manager->GetTotalUsedMemStatistics() << std::endl;
  mem_manager->FreeMemFromMemPool(ptr);
  std::cout << "Free ptr:" << ptr << std::endl;
  std::cout << "total used size after free: " << mem_manager->GetTotalUsedMemStatistics() << std::endl;
}

void AscendSharedAllocator::CheckStream(const aclrtStream stream) {
  static aclrtStream stream_ = nullptr;
  if (stream_ == nullptr) {
    stream_ = stream;
  } else if (stream_ != stream) {
    MS_LOG(EXCEPTION) << "Shared allocator only supports sharing to one stream.";
  }
}
}  // namespace mindspore

extern "C" {
void *Alloc(ssize_t size, int device, aclrtStream stream) {
  mindspore::ContextGuard guard;
  mindspore::AscendSharedAllocator::CheckStream(stream);
  auto ms_context = mindspore::MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(mindspore::MS_CTX_DEVICE_ID);
  if (device_id != static_cast<uint32_t>(device)) {
    MS_LOG(EXCEPTION) << "Shared allocator device id is not equal to MS current device id, shared device id:" << device
                      << ", current device id:" << device_id;
  }
  return mindspore::AscendSharedAllocator::getInstance().alloc(size);
}
void Free(void *ptr, ssize_t size, int device, aclrtStream stream) {
  mindspore::ContextGuard guard;
  mindspore::AscendSharedAllocator::getInstance().CheckStream(stream);
  auto ms_context = mindspore::MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(mindspore::MS_CTX_DEVICE_ID);
  if (device_id != static_cast<uint32_t>(device)) {
    MS_LOG(EXCEPTION) << "Shared allocator device id is not equal to MS current device id, shared device id:" << device
                      << ", current device id:" << device_id;
  }
  mindspore::AscendSharedAllocator::getInstance().free(ptr);
}
}
