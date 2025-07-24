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
#include "runtime/device/res_manager/allocator.h"
#include "include/common/utils/utils.h"
#include "ops_utils/op_constants.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
constexpr size_t kAlignBytes = 32;
constexpr int kMaxDeviceNum = 4;
static Allocator *g_allocator[kMaxDeviceNum];

void SetAllocator(DeviceType device_type, Allocator *alloc) { g_allocator[static_cast<int>(device_type)] = alloc; }

Allocator *GetAllocator(DeviceType device_type) {
  if (MS_LIKELY(device_type == DeviceType::kUnknown)) {
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
    device_type = device::GetDeviceTypeByName(device_name);
  }
  const auto &allocator = g_allocator[static_cast<int>(device_type)];
  MS_EXCEPTION_IF_NULL(allocator);
  return allocator;
}

bool Allocator::Alloc(DeviceAddress *const &address, uint32_t stream_id) const {
  MS_EXCEPTION_IF_NULL(address);
  if (address->GetPtr() != nullptr) {
    MS_LOG(ERROR) << "Memory leak detected!";
    return false;
  }

  if (stream_id == UINT32_MAX) {
    stream_id = address->stream_id();
  }
  auto device_ptr = Alloc(address->GetSize(), stream_id);
  if (!device_ptr) {
    MS_LOG(WARNING) << "Allocate memory failed for size: " << address->GetSize();
    return false;
  }
  address->set_ptr(device_ptr);
  address->set_from_mem_pool(true);
  static std::string name = "Allocate memory";
  address->IncreaseNewRefCount(name);
  return true;
}

void Allocator::Free(DeviceAddress *const &address) const {
  MS_EXCEPTION_IF_NULL(address);
  if (address->GetPtr() == nullptr) {
    MS_LOG(EXCEPTION) << "Device ptr is null in device address:" << address << " to release!";
  }

  if (!address->from_mem_pool()) {
    MS_LOG(DEBUG) << "device address:" << address << " ptr:" << address->GetMutablePtr() << " not from pool";
    return;
  }
  MS_LOG(DEBUG) << "Free memory from device address:" << address << " ptr:" << address->GetMutablePtr();
  Free(address->GetMutablePtr());
  address->set_ptr(nullptr);
}

size_t Allocator::GetCommonAlignSize(size_t input_size) {
  return ((input_size + kMemAlignSize + kAlignBytes - 1) / kMemAlignSize) * kMemAlignSize;
}

size_t Allocator::GetCommunicationAlignSize(size_t input_size) {
  return ((input_size + kMemAlignSize - 1) / kMemAlignSize) * kMemAlignSize + kTwiceMemAlignSize;
}

size_t Allocator::GetAvailableMemSize() {
  auto available_mem_size =
    memory_pool_->free_mem_size() + memory_pool_->TotalMemStatistics() - memory_pool_->TotalUsedMemStatistics();
  return available_mem_size;
}

uint8_t *Allocator::MallocOutputMem(const AnfNodePtr &node, size_t index, MemType type, size_t size,
                                    const DeviceAddressPtr &address, bool comm_mem) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(address);
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  uint8_t *ptr = nullptr;
  if (comm_mem) {
    bool communication_mem = false;
    if (context_ptr->get_param<bool>(MS_CTX_ENABLE_HCCL)) {
      communication_mem = true;
    }
    if (type == MemType::kStaticMem) {
      ptr = MallocStaticMem(size, communication_mem);
      address->set_from_mem_pool(true);
      if (communication_mem) {
        address->set_communication_ptr(ptr - kMemAlignSize);
      }
    } else {
      ptr = MallocDynamicMem(size, communication_mem);
    }
    address->SetDevicePtr(ptr);
    return ptr;
  }

  if (type == MemType::kStaticMem) {
    ptr = MallocStaticMem(size, false);
    address->set_from_mem_pool(true);
  } else if (type == MemType::kDynamicMem) {
    ptr = MallocDynamicMem(size, false);
  }
  address->SetDevicePtr(ptr);
  return ptr;
}

uint8_t *Allocator::MallocWorkSpaceMem(const AnfNodePtr &node, size_t index, MemType type, size_t size) {
  return MallocDynamicMem(size, false);
}

uint8_t *Allocator::MallocWorkSpaceMem(size_t size) { return MallocDynamicMem(size, false); }

uint8_t *Allocator::MallocMem(MemType type, size_t size, const DeviceAddressPtr &address, uint32_t graph_id) {
  MS_EXCEPTION_IF_NULL(address);
  uint8_t *ptr = nullptr;
  if (type == MemType::kStaticMem) {
    ptr = MallocStaticMem(size, false, graph_id);
    address->set_from_mem_pool(true);
  } else if (type == MemType::kDynamicMem) {
    ptr = MallocDynamicMem(size, false);
  }
  address->SetDevicePtr(ptr);
  return ptr;
}

uint8_t *Allocator::MallocDynamicMem(size_t size, bool communication_mem) {
  MS_LOG(INFO) << "Call default dynamic malloc " << size << " v " << communication_mem;
  return nullptr;
}
}  // namespace device
}  // namespace mindspore
