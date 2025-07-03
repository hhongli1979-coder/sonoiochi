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

#include "plugin/res_manager/gpu/gpu_allocator.h"
#include <cuda.h>
#include "common/device_type.h"
#include "include/backend/mem_reuse/mem_tracker.h"
#include "plugin/res_manager/gpu/device/gpu_device_manager.h"
#include "plugin/res_manager/gpu/device/gpu_memory_pool.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace gpu {
void GPUAllocator::Initialize() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  memory_pool_ = &GPUMemoryAllocator::GetInstance();

  auto device_addr = memory_pool_->AllocTensorMem(1, false, false, kDefaultStreamIndex);
  if (!device_addr) {
    MS_LOG(EXCEPTION) << "Dynamic memory pool init error.";
  }

  memory_pool_->FreeTensorMem(device_ptr);
  if (ms_context->get_param<bool>(MS_CTX_ENABLE_MEM_OFFLOAD)) {
    swap_manager_ = std::make_shared<SwapManager>(GPUDeviceManager::GetInstance().default_stream_id(), memory_pool_,
                                                  &GPUPinMemPool::GetInstance());
  }
}

void GPUAllocator::Finalize() { memory_pool_->ReleaseDeviceRes(); }

void *GPUAllocator::Alloc(size_t size, uint32_t stream_id = kDefaultStreamIndex) {
  if (!BindDeviceToCurrentThread(false)) {
    return nullptr;
  }
  if (swap_manager_ != nullptr) {
    return swap_manager_->AllocDeviceMemory(size, stream_id);
  }
  return memory_pool_->AllocTensorMem(size, false, false, stream_id);
}

void GPUAllocator::Free(void *address_ptr) {
  MS_EXCEPTION_IF_NULL(address_ptr);
  memory_pool_->FreeTensorMem(address_ptr);
}

bool GPUAllocator::Alloc(DeviceAddress *const &address, uint32_t stream_id = UINT32_MAX) {
  MS_EXCEPTION_IF_NULL(address);
  auto device_name_in_address = GetDeviceNameByType(static_cast<const DeviceType>(address->GetDeviceType()));
  if (device_name_in_address != GetDeviceNameByType(res_key_.device_name_)) {
    MS_LOG(EXCEPTION) << "The device address type is wrong: type name in address:" << device_name_in_address
                      << ", type name in context:" << GetDeviceNameByType(res_key_.device_name_);
  }

  if (address->GetPtr() != nullptr) {
    MS_LOG(ERROR) << "Memory leak detected!";
    return false;
  }

  if (!BindDeviceToCurrentThread(false)) {
    return false;
  }

  if (stream_id == UINT32_MAX) {
    stream_id = address->stream_id();
  }

  void *device_ptr;
  if (swap_manager_ != nullptr) {
    device_ptr = swap_manager_->AllocDeviceMemory(address->GetSize(), stream_id);
  } else {
    device_ptr = memory_pool_->AllocTensorMem(address->GetSize(), address->from_persistent_mem(), false, stream_id);
  }
  if (!device_ptr) {
    return false;
  }

  address->set_ptr(device_ptr);
  address->set_from_mem_pool(true);
  static std::string name = "Alloc memory";
  address->IncreaseNewRefCount(name);
  device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(BindDevicePtr, address, device_ptr);
  return true;
}

std::vector<void *> GPUAllocator::AllocateContinuousMemory(const std::vector<size_t> &size_list,
                                                           uint32_t stream_id = kDefaultStreamIndex) {
  if (!BindDeviceToCurrentThread(false)) {
    std::vector<void *> ptr_list;
    return ptr_list;
  }

  // Memory allocation ensures memory alignment.
  std::vector<size_t> align_size_list;
  for (size_t size : size_list) {
    auto align_size = memory_pool_->AlignMemorySize(size);
    (void)align_size_list.emplace_back(align_size);
  }
  if (swap_manager_ != nullptr) {
    return swap_manager_->AllocDeviceContinuousMem(align_size_list, stream_id);
  }
  return memory_pool_->AllocContinuousTensorMem(size_list, stream_id);
}

std::pair<std::vector<size_t>, std::vector<size_t>> GPUAllocator::AllocDeviceMemoryForTensorList(
  const std::vector<tensor::TensorPtr> &tensor_list, bool enable_mem_align) {
  std::vector<size_t> before_padding_sizes = GetUniqueTensorListSize(tensor_list);
  std::vector<size_t> after_padding_sizes;
  for (auto &size : before_padding_sizes) {
    auto align_size = memory_pool_->AlignMemorySize(size);
    after_padding_sizes.emplace_back(align_size);
  }
  auto stream_id = GPUDeviceManager::GetInstance().default_stream_id();
  auto device_ptr_list = AllocateContinuousMemory(before_padding_sizes, stream_id);
  for (size_t i = 0; i < after_padding_sizes.size(); ++i) {
    auto ret = cudaMemset(device_ptr_list[i], 0, after_padding_sizes[i]);
    if (ret != cudaSuccess) {
      MS_LOG(EXCEPTION) << "cudaMemcpy failed, ret[" << static_cast<int>(ret) << "], " << cudaGetErrorString(ret);
    }
    MS_LOG(DEBUG) << "Clear ptr:" << device_ptr_list[i] << ", size:" << after_padding_sizes[i];
  }

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  ResKey res_key{GetDeviceTypeByName(device_name), device_id};
  auto res_manager = HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);

  // create device for all tensor in tensor list
  for (size_t i = 0; i < tensor_list.size(); ++i) {
    const auto &tensor = tensor_list[i];
    const auto &ptr = device_ptr_list[i];
    auto device_address =
      res_manager->CreateDeviceAddress(ptr, before_padding_sizes[i], tensor->shape(), Format::DEFAULT_FORMAT,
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
  }
  return std::make_pair(before_padding_sizes, after_padding_sizes);
}

size_t GPUAllocator::GetTotalMemStatistics() const {
  return memory_pool_->TotalMemStatistics();
}
size_t GPUAllocator::GetTotalUsedMemStatistics() const {
  return memory_pool_->TotalUsedMemStatistics();
}
size_t GPUAllocator::GetTotalIdleMemStatistics() const {
  return memory_pool_->TotalIdleMemStatistics();
}
size_t GPUAllocator::GetTotalEagerFreeMemStatistics() const {
  return memory_pool_->TotalEagerFreeMemStatistics();
}
size_t GPUAllocator::GetUsedMemPeakStatistics() const {
  return memory_pool_->UsedMemPeakStatistics();
}
size_t GPUAllocator::GetReservedMemPeakStatistics() const {
  return memory_pool_->ReservedMemPeakStatistics();
}
std::unordered_map<std::string, std::size_t> GPUAllocator::GetBlockCountsStatistics() const {
  return memory_pool_->BlockCountsStatistics();
}
std::unordered_map<std::string, std::size_t> GPUAllocator::GetBlockUnitSizeStatistics() const {
  return memory_pool_->BlockUnitSizeStatistics();
}
DeviceMemInfo GPUAllocator::GetCommonMemBlocksInfoStatistics() const {
  return memory_pool_->CommonMemBlocksInfoStatistics();
}
DeviceMemInfo GPUAllocator::GetPersistentMemBlocksInfoStatistics() const {
  return memory_pool_->PersistentMemBlocksInfoStatistics();
}
void GPUAllocator::ResetMaxMemoryReserved() {
  memory_pool_->ResetMaxMemoryReserved();
}
void GPUAllocator::ResetMaxMemoryAllocated() {
  memory_pool_->ResetMaxMemoryAllocated();
}

static thread_local bool cur_thread_device_inited{false};

bool GPUAllocator::BindDeviceToCurrentThread(bool force_bind) const {
  if (cur_thread_device_inited && !force_bind) {
    return true;
  }

  if (!CudaDriver::SetDevice(UintToInt(res_key_.device_id_))) {
    MS_LOG(ERROR) << "Failed to set device id: " << res_key_.device_id_;
    return false;
  }

  cur_thread_device_inited = true;
  return true;
}
}  // namespace gpu
}  // namespace device
}  // namespace mindspore