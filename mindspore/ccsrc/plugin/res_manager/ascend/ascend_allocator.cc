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

#include "plugin/res_manager/ascend/ascend_allocator.h"
#include <algorithm>
#include "plugin/res_manager/ascend/ascend_device_address/ascend_device_address.h"
#include "plugin/res_manager/ascend/hal_manager/ascend_hal_manager.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_memory_adapter.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_pin_mem_pool.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "runtime/device/res_manager/tensor_array.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace ascend {
void AscendAllocator::Initialize() {
  (void)AscendMemAdapter::GetInstance()->Initialize();
  memory_pool_ = &AscendMemoryPool::GetInstance();
  swap_manager_ = std::make_shared<SwapManager>(kDefaultStreamIndex, memory_pool_, &AscendPinMemPool::GetInstance());

  enable_memory_tracker_ = tracker::MemTrackerManager::GetInstance().IsEnabled();
  MS_EXCEPTION_IF_NULL(memory_pool_);
  MS_EXCEPTION_IF_NULL(swap_manager_);
}

void AscendAllocator::Finalize() {
  AscendMemoryPool::GetInstance().ReleaseDeviceRes();
  (void)AscendMemAdapter::GetInstance()->DeInitialize();
}

void *AscendAllocator::Alloc(size_t size, uint32_t stream_id) const {
  auto align_size = GetCommonAlignSize(size);
  return memory_pool_->AllocTensorMem(align_size, false, false, stream_id);
}

void AscendAllocator::Free(void *address_ptr) const { memory_pool_->FreeTensorMem(address_ptr); }

bool AscendAllocator::Alloc(DeviceAddress *const &address, uint32_t stream_id) const {
  MS_EXCEPTION_IF_NULL(address);

  if (address->pointer_ref_count()->ptr() != nullptr) {
    MS_LOG(ERROR) << "Memory leak detected!";
    return false;
  }

  AscendHalManager::GetInstance().SetContext(device_id_);

  void *device_ptr = nullptr;

  if (stream_id == UINT32_MAX) {
    stream_id = address->stream_id();
  }

  const auto &hete_info = address->heterogeneous_info();

  if (hete_info != nullptr) {
    address->IncreaseNewRefCount();
    return AllocateForHete(address, hete_info);
  }

  auto align_size = GetCommonAlignSize(address->GetSize());
  device_ptr =
    memory_pool_->AllocTensorMem(align_size, address->from_persistent_mem(), address->need_recycle(), stream_id);
  if (!device_ptr) {
    return false;
  }

  address->set_ptr(device_ptr);
  address->set_from_mem_pool(true);
  address->IncreaseNewRefCount();
  if (enable_memory_tracker_) {
    tracker::CALL_MEMORY_TRACKER_WITH_FILE(BindDevicePtr, address, device_ptr);
  }
  return true;
}

bool AscendAllocator::AllocateForHete(DeviceAddress *const &address, HeterogeneousInfoPtr hete_info) const {
  if (hete_info->need_alloc_hete_res_ == NeedAllocateHeteRes::NeedHostMem) {
    if (hete_info->host_ptr_ != nullptr) {
      MS_LOG(ERROR) << "Memory leak detected!";
      return false;
    }
    auto host_ptr = swap_manager_->AllocHostMemory(address->GetSize());
    hete_info->host_ptr_ = host_ptr;
    address->set_from_mem_pool(true);
  }
  if (hete_info->need_alloc_hete_res_ == NeedAllocateHeteRes::NeedDiskFile) {
    if (!hete_info->file_name_.empty()) {
      MS_LOG(ERROR) << "Memory leak detected!";
      return false;
    }
    auto file_name = swap_manager_->GetSwapFileName(device_id_);
    swap_manager_->CreateFile(file_name, address->GetSize());
    hete_info->file_name_ = file_name;
  }
  return true;
}

void AscendAllocator::Free(DeviceAddress *const &address) const {
  MS_EXCEPTION_IF_NULL(address);
  const auto &hete_info = address->heterogeneous_info();
  if (hete_info != nullptr) {
    FreeForHete(hete_info);
  }

  void *device_ptr = address->GetMutablePtr();
  if (device_ptr != nullptr) {
    if (!address->from_mem_pool()) {
      MS_LOG(DEBUG) << "device address:" << address << " ptr:" << device_ptr << " not from pool";
      return;
    }

    MS_LOG(DEBUG) << "Free memory from device address:" << address << " ptr:" << device_ptr;
    Free(device_ptr);
    address->set_ptr(nullptr);
  }
}

void AscendAllocator::FreeForHete(HeterogeneousInfoPtr hete_info) const {
  MS_EXCEPTION_IF_NULL(hete_info);
  if (hete_info->host_ptr_ != nullptr) {
    swap_manager_->FreeHostMemory(hete_info->host_ptr_);
    hete_info->host_ptr_ = nullptr;
  }
  if (!hete_info->file_name_.empty()) {
    swap_manager_->DeleteFile(hete_info->file_name_);
    hete_info->file_name_ = "";
  }
}

std::vector<void *> AscendAllocator::AllocateContinuousMemory(const std::vector<size_t> &size_list,
                                                              uint32_t stream_id) const {
  AscendHalManager::GetInstance().SetContext(device_id_);

  std::vector<size_t> aligned_size_list;
  for (auto size : size_list) {
    auto align_size = GetCommonAlignSize(size);
    aligned_size_list.emplace_back(align_size);
  }
  return memory_pool_->AllocContinuousTensorMem(aligned_size_list, stream_id);
}

void AscendAllocator::FreePartMemorys(const std::vector<void *> &free_addrs, const std::vector<void *> &keep_addrs,
                                      const std::vector<size_t> &keep_addr_sizes) const {
  memory_pool_->FreePartTensorMems(free_addrs, keep_addrs, keep_addr_sizes);
}

void AscendAllocator::DefragMemory() { memory_pool_->DefragMemory(); }

size_t AscendAllocator::GetMaxUsedMemorySize() const { return memory_pool_->GetMaxUsedMemSize(); }

// Relevant function to manage memory statistics
size_t AscendAllocator::GetTotalMemStatistics() const { return memory_pool_->TotalMemStatistics(); }

size_t AscendAllocator::GetTotalUsedMemStatistics() const { return memory_pool_->TotalUsedMemStatistics(); }

size_t AscendAllocator::GetTotalIdleMemStatistics() const { return memory_pool_->TotalIdleMemStatistics(); }

size_t AscendAllocator::GetTotalEagerFreeMemStatistics() const { return memory_pool_->TotalEagerFreeMemStatistics(); }

size_t AscendAllocator::GetUsedMemPeakStatistics() const { return memory_pool_->MaxMemAllocatedStatistics(); }

size_t AscendAllocator::GetReservedMemPeakStatistics() const { return memory_pool_->MaxMemReservedStatistics(); }

std::unordered_map<std::string, std::size_t> AscendAllocator::GetBlockCountsStatistics() const {
  return memory_pool_->BlockCountsStatistics();
}

std::unordered_map<std::string, std::size_t> AscendAllocator::GetBlockUnitSizeStatistics() const {
  return memory_pool_->BlockUnitSizeStatistics();
}

std::unordered_map<DeviceMemPtr, std::unordered_map<std::string, size_t>>
AscendAllocator::GetCommonMemBlocksInfoStatistics() const {
  return memory_pool_->CommonMemBlocksInfoStatistics();
}

std::unordered_map<DeviceMemPtr, std::unordered_map<std::string, size_t>>
AscendAllocator::GetPersistentMemBlocksInfoStatistics() const {
  return memory_pool_->PersistentMemBlocksInfoStatistics();
}

void AscendAllocator::ResetMaxMemoryReserved() { memory_pool_->ResetMaxMemReserved(); }

void AscendAllocator::ResetMaxMemoryAllocated() { memory_pool_->ResetMaxMemAllocated(); }

size_t AscendAllocator::EmptyCache() { return memory_pool_->EmptyCache(); }

void AscendAllocator::SwapIn(const void *host_ptr, void *device_ptr, size_t mem_size, void *stream) {
  if (stream == nullptr) {
    auto ret_rt_memcpy =
      CALL_ASCEND_API(aclrtMemcpy, device_ptr, mem_size, host_ptr, mem_size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret_rt_memcpy != ACL_ERROR_NONE) {
      MS_EXCEPTION(DeviceProcessError) << "SwapIn aclrtMemcpy failed.";
    }
  } else {
    auto ret_rt_memcpy =
      CALL_ASCEND_API(aclrtMemcpyAsync, device_ptr, mem_size, host_ptr, mem_size, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (ret_rt_memcpy != ACL_ERROR_NONE) {
      MS_EXCEPTION(DeviceProcessError) << "SwapIn aclrtMemcpyAsync failed.";
    }
    if (CALL_ASCEND_API(aclrtSynchronizeStreamWithTimeout, stream, -1) != ACL_ERROR_NONE) {
      MS_EXCEPTION(DeviceProcessError) << "Call runtime aclrtSynchronizeStreamWithTimeout error.";
    }
  }
}

void AscendAllocator::SwapOut(const void *device_ptr, void *host_ptr, size_t mem_size, void *stream) {
  if (stream == nullptr) {
    auto ret_rt_memcpy =
      CALL_ASCEND_API(aclrtMemcpy, host_ptr, mem_size, device_ptr, mem_size, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret_rt_memcpy != ACL_ERROR_NONE) {
      MS_EXCEPTION(DeviceProcessError) << "SwapOut aclrtMemcpy failed.";
    }
  } else {
    auto ret_rt_memcpy =
      CALL_ASCEND_API(aclrtMemcpyAsync, host_ptr, mem_size, device_ptr, mem_size, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (ret_rt_memcpy != ACL_ERROR_NONE) {
      MS_EXCEPTION(DeviceProcessError) << "SwapOut aclrtMemcpyAsync failed.";
    }
    if (CALL_ASCEND_API(aclrtSynchronizeStreamWithTimeout, stream, -1) != ACL_ERROR_NONE) {
      MS_EXCEPTION(DeviceProcessError) << "Call runtime aclrtSynchronizeStreamWithTimeout error.";
    }
  }
}

Format GetFormat(const tensor::TensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  auto format = Format::DEFAULT_FORMAT;
  if (tensor->device_address() != nullptr) {
    const auto temp_device_address = tensor->device_address();
    auto const device_address = std::dynamic_pointer_cast<const DeviceAddress>(temp_device_address);
    MS_EXCEPTION_IF_NULL(device_address);
    if (device_address->device_name() != "CPU") {
      auto const src_device_address = std::dynamic_pointer_cast<const AscendDeviceAddress>(temp_device_address);
      MS_EXCEPTION_IF_NULL(src_device_address);
      format = FromStrToEnum(src_device_address->format());
    } else {
      tensor->data_sync();
      tensor->set_device_address(nullptr);
    }
  }
  return format;
}

std::pair<std::vector<size_t>, std::vector<size_t>> AscendAllocator::AllocDeviceMemoryForTensorList(
  const std::vector<tensor::TensorPtr> &tensor_list, bool enable_mem_align) {
  MS_LOG(INFO) << "Start AllocDeviceMemoryForTensorList";
  std::vector<size_t> before_padding_sizes = GetUniqueTensorListSize(tensor_list);
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  ResKey res_key{GetDeviceTypeByName(device_name), device_id};
  auto res_manager = HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);
  if (enable_mem_align == false) {
    size_t total_size = std::accumulate(before_padding_sizes.begin(), before_padding_sizes.end(), IntToSize(0));
    auto stream_id = res_manager->DefaultStream();
    auto total_align_size = GetCommonAlignSize(total_size);
    auto device_ptr = memory_pool_->AllocTensorMem(total_align_size, false, false, stream_id);
    tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddCompileTimeMemInfo, "PyNative", total_align_size, device_ptr,
                                           memory::mem_pool::MemType::kContinuousMemory);
    if (!device_ptr) {
      MS_LOG(EXCEPTION) << "Alloc device memory failed!";
    }

    // create device for all tensor in tensor list
    char *ptr = reinterpret_cast<char *>(device_ptr);
    for (size_t i = 0; i < tensor_list.size(); ++i) {
      const auto &tensor = tensor_list[i];
      auto format = GetFormat(tensor);
      auto device_address =
        res_manager->CreateDeviceAddress(reinterpret_cast<void *>(ptr), before_padding_sizes[i], tensor->shape(),
                                         format, tensor->data_type(), device_name, device_id, stream_id);
      MS_LOG(DEBUG) << "Create DeviceAddress, ptr:" << reinterpret_cast<void *>(ptr)
                    << ", size:" << before_padding_sizes[i] << ", shape:" << tensor->shape()
                    << ", data_type:" << TypeIdToString(tensor->data_type());
      MS_EXCEPTION_IF_NULL(device_address);
      if (tensor->device_address() == nullptr) {
        device_address->SyncHostToDevice(before_padding_sizes[i], tensor->data_c());
      } else {
        device_address->SyncDeviceToDevice(tensor->device_address().get());
      }
      tensor->set_device_address(device_address);
      tracker::CALL_MEMORY_TRACKER_WITH_FILE(MarkTensorAsOutput, "PyNative", device_address->device_name(), device_ptr,
                                             tensor->data_type(), tensor->shape(), tensor->storage_info());
      ptr += before_padding_sizes[i];
    }
    std::vector<size_t> after_padding_sizes(before_padding_sizes.size());
    std::copy(before_padding_sizes.begin(), before_padding_sizes.end(), after_padding_sizes.begin());
    after_padding_sizes.back() = total_align_size - total_size + before_padding_sizes.back();
    return std::make_pair(before_padding_sizes, after_padding_sizes);
  }

  std::vector<size_t> after_padding_sizes;
  for (auto &size : before_padding_sizes) {
    auto align_size = GetCommonAlignSize(size);
    after_padding_sizes.emplace_back(align_size);
  }
  auto stream_id = res_manager->DefaultStream();
  auto device_ptr_list = AllocateContinuousMemory(before_padding_sizes, stream_id);
  for (size_t i = 0; i < after_padding_sizes.size(); ++i) {
    auto acl_ret = CALL_ASCEND_API(aclrtMemset, device_ptr_list[i], after_padding_sizes[i], 0, after_padding_sizes[i]);
    if (acl_ret != ACL_RT_SUCCESS) {
      MS_LOG(EXCEPTION) << "Clear overflow memory failed, aclrtMemset size = " << after_padding_sizes[i]
                        << ", ret = " << acl_ret;
    }
    MS_LOG(DEBUG) << "Clear ptr:" << device_ptr_list[i] << ", size:" << after_padding_sizes[i];
  }

  // create device for all tensor in tensor list
  for (size_t i = 0; i < tensor_list.size(); ++i) {
    const auto &tensor = tensor_list[i];
    const auto &ptr = device_ptr_list[i];
    auto format = GetFormat(tensor);
    auto device_address = res_manager->CreateDeviceAddress(ptr, before_padding_sizes[i], tensor->shape(), format,
                                                           tensor->data_type(), device_name, device_id, stream_id);
    MS_LOG(DEBUG) << "Create DeviceAddress, ptr:" << ptr << ", size:" << before_padding_sizes[i]
                  << ", shape:" << tensor->shape() << ", data_type:" << TypeIdToString(tensor->data_type());
    MS_EXCEPTION_IF_NULL(device_address);
    if (tensor->device_address() == nullptr) {
      device_address->SyncHostToDevice(before_padding_sizes[i], tensor->data_c());
    } else {
      device_address->SyncDeviceToDevice(tensor->device_address().get());
    }
    tensor->set_device_address(device_address);
    tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddCompileTimeMemInfo, "PyNative", before_padding_sizes[i], ptr,
                                           memory::mem_pool::MemType::kContinuousMemory);
    tracker::CALL_MEMORY_TRACKER_WITH_FILE(MarkTensorAsOutput, "PyNative", device_address->device_name(), ptr,
                                           tensor->data_type(), tensor->shape(), tensor->storage_info());
  }
  return std::make_pair(before_padding_sizes, after_padding_sizes);
}

bool AscendAllocator::RecordEvent(int64_t task_id_on_stream, uint32_t user_stream_id,
                                  const std::vector<std::pair<uint32_t, DeviceMemPtr>> &memory_stream_addresses,
                                  const DeviceEventPtr &input_event) {
  return memory_pool_->RecordEvent(task_id_on_stream, user_stream_id, memory_stream_addresses, input_event);
}

bool AscendAllocator::WaitEvent(int64_t task_id_on_stream, uint32_t user_stream_id, uint32_t memory_stream_id) {
  return memory_pool_->WaitEvent(task_id_on_stream, user_stream_id, memory_stream_id);
}

bool AscendAllocator::WaitEvent(int64_t task_id_on_stream, uint32_t user_stream_id) {
  return memory_pool_->WaitEvent(task_id_on_stream, user_stream_id);
}

void *AscendAllocator::AllocateStaticMemory(size_t size, uint32_t stream_id) const {
  auto align_size = GetCommonAlignSize(size);
  return memory_pool_->AllocTensorMem(align_size, true, false, stream_id);
}

void AscendAllocator::ResetDynamicMemory() { AscendMemAdapter::GetInstance()->ResetDynamicMemory(); }

bool AscendAllocator::SyncAllEvents() { return memory_pool_->SyncAllEvents(); }

uint8_t *AscendAllocator::MallocStaticMem(size_t size, bool communication_mem, uint32_t graph_id) {
  size_t align_size = 0;
  if (communication_mem) {
    align_size = GetCommunicationAlignSize(size);
  } else {
    align_size = GetCommonAlignSize(size);
  }
  MS_LOG(INFO) << "Malloc Memory for Static: size[" << align_size << "] communication_mem:" << communication_mem;

  uint8_t *alloc_address = reinterpret_cast<uint8_t *>(AscendMemoryPool::GetInstance().AllocTensorMem(align_size));
  if (alloc_address != nullptr) {
    // create protect area [kMemAlignSize -- data -- kMemAlignSize] for communication node memory
    return communication_mem ? alloc_address + kMemAlignSize : alloc_address;
  }
  MS_LOG(EXCEPTION) << "#umsg#Framework Error Message:#umsg#Fail to alloc memory, size: " << align_size
                    << "B, memory statistics:" << AscendMemAdapter::GetInstance()->DevMemStatistics();
}

uint8_t *AscendAllocator::MallocDynamicMem(size_t size, bool communication_mem) {
  size_t align_size = 0;
  if (communication_mem) {
    align_size = GetCommunicationAlignSize(size);
  } else {
    align_size = GetCommonAlignSize(size);
  }
  MS_LOG(INFO) << "Malloc Memory for Dynamic: size[" << align_size << "] communication_mem: " << communication_mem;

  uint8_t *alloc_address =
    reinterpret_cast<uint8_t *>(AscendMemAdapter::GetInstance()->MallocDynamicDevMem(align_size));
  MS_EXCEPTION_IF_NULL(alloc_address);
  // create protect area [kMemAlignSize -- data -- kMemAlignSize] for communication node memory
  return communication_mem ? alloc_address + kMemAlignSize : alloc_address;
}

static AscendAllocator g_ascend_allocator;

REGISTER_ALLOCATOR(DeviceType::kAscend, &g_ascend_allocator)
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
