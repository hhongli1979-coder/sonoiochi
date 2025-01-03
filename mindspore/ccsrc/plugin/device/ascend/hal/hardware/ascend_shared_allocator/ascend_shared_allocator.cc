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

#include "plugin/device/ascend/hal/hardware/ascend_shared_allocator/ascend_shared_allocator.h"

#include "runtime/device/res_manager/hal_res_manager.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/hal/hardware/ascend_device_res_manager.h"
namespace mindspore {
AscendSharedAllocator &AscendSharedAllocator::getInstance() {
  static AscendSharedAllocator instance;
  return instance;
}

void AscendSharedAllocator::Init() {
  if (initialized_) {
    return;
  }
  auto ms_context = MsContext::GetInstance();
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  device::ResKey res_key{device::GetDeviceTypeByName(device_name), device_id};
  auto res_manager_ = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  device_context_ = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({kAscendDevice, device_id});
  mem_manager_ = res_manager_->mem_manager();
  initialized_ = true;
}

void *AscendSharedAllocator::alloc(size_t size) {
  Init();
  auto mem_manager = mem_manager_.lock();
  if (mem_manager == nullptr) {
    MS_LOG(EXCEPTION) << "Memory manager has been released.";
  }
  return mem_manager->MallocMemFromMemPool(size, false, false);
}

void AscendSharedAllocator::free(void *ptr) {
  Init();
  auto mem_manager = mem_manager_.lock();
  if (mem_manager == nullptr) {
    MS_LOG(WARNING) << "Memory manager has been released.";
    return;
  }
  mem_manager->FreeMemFromMemPool(ptr);
}

void AscendSharedAllocator::CheckStream(aclrtStream stream) {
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
  mindspore::AscendSharedAllocator::getInstance().CheckStream(stream);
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