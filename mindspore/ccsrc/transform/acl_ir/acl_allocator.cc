/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "transform/acl_ir/acl_allocator.h"
#include <memory>
#include <string>
#include "acl/acl_rt_allocator.h"
#include "include/backend/device_address.h"
#include "runtime/hardware/device_context_manager.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace transform {
void AclAllocator::Initialize() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto device_target = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  device_context_ = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({device_target, device_id});
  MS_EXCEPTION_IF_NULL(device_context_);
}

void *AclAllocator::AllocFunc(void *obj, size_t size) {
  MS_EXCEPTION_IF_NULL(obj);
  auto allocator = static_cast<AclAllocator *>(obj);
  MS_EXCEPTION_IF_NULL(allocator);
  MS_EXCEPTION_IF_NULL(allocator->device_context_);
  auto block = allocator->device_context_->device_res_manager_->AllocateMemory(size);
  if (block == nullptr) {
    MS_LOG(EXCEPTION) << "Malloc Mem From Mem Pool failed, size:" << size;
  }
  return block;
}

void *AclAllocator::AllocAdviseFunc(void *obj, size_t size, void *addr) {
  MS_EXCEPTION_IF_NULL(obj);
  MS_EXCEPTION_IF_NULL(addr);
  addr = AclAllocator::AllocFunc(obj, size);
  return addr;
}

void AclAllocator::FreeFunc(void *obj, void *block) {
  MS_EXCEPTION_IF_NULL(obj);
  auto allocator = static_cast<AclAllocator *>(obj);
  MS_EXCEPTION_IF_NULL(allocator);
  MS_EXCEPTION_IF_NULL(allocator->device_context_);
  allocator->device_context_->device_res_manager_->FreeMemory(block);
}

void *AclAllocator::GetAddrFromBlock(void *block) {
  MS_EXCEPTION_IF_NULL(block);
  return block;
}

AclAllocatorRegister::AclAllocatorRegister() {
  allocator_obj_ = new AclAllocator();
  MS_EXCEPTION_IF_NULL(allocator_obj_);
  allocator_obj_->Initialize();

  allocator_desc_ = aclrtAllocatorCreateDesc();
  MS_EXCEPTION_IF_NULL(allocator_desc_);
  (void)aclrtAllocatorSetObjToDesc(allocator_desc_, allocator_obj_);
  (void)aclrtAllocatorSetAllocFuncToDesc(allocator_desc_, AclAllocator::AllocFunc);
  (void)aclrtAllocatorSetFreeFuncToDesc(allocator_desc_, AclAllocator::FreeFunc);
  (void)aclrtAllocatorSetAllocAdviseFuncToDesc(allocator_desc_, AclAllocator::AllocAdviseFunc);
  (void)aclrtAllocatorSetGetAddrFromBlockFuncToDesc(allocator_desc_, AclAllocator::GetAddrFromBlock);
}

AclAllocatorRegister::~AclAllocatorRegister() {
  if (allocator_obj_ != nullptr) {
    delete allocator_obj_;
    allocator_obj_ = nullptr;
  }
  (void)aclrtAllocatorDestroyDesc(allocator_desc_);
  for (auto stream : streams_) {
    (void)aclrtAllocatorUnregister(stream);
  }
}

AclAllocatorRegister &AclAllocatorRegister::Instance() {
  static AclAllocatorRegister instance;
  return instance;
}

void AclAllocatorRegister::RegisterAllocator(void *stream) {
  if (streams_.find(stream) == streams_.end()) {
    (void)aclrtAllocatorRegister(stream, allocator_desc_);
    (void)streams_.insert(stream);
  }
}
}  // namespace transform
}  // namespace mindspore
