/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#include "plugin/res_manager/gpu/device/gpu_device_address.h"
#include <vector>
#include <memory>
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "ir/tensor.h"
#include "plugin/res_manager/gpu/device/gpu_device_manager.h"
#include "plugin/res_manager/gpu/device/gpu_memory_allocator.h"
#include "plugin/res_manager/gpu/device/gpu_hash_table_util.h"
#include "plugin/device/gpu/hal/device/gpu_common.h"
#include "plugin/res_manager/gpu/device/gpu_event.h"
#include "runtime/device/res_manager/hal_res_manager.h"

#include "ir/tensor_api.h"
namespace mindspore {
namespace device {
namespace gpu {
void GPUDeviceAddress::SetDevicePtrDeleter() {
  if (address_common_ == nullptr || address_common_->pointer_ref_count_ == nullptr) {
    return;
  }
  address_common_->pointer_ref_count_->set_deleter([](void *ptr, bool from_mem_pool) {
    if (ptr != nullptr && from_mem_pool) {
      GPUMemoryAllocator::GetInstance().FreeTensorMem(ptr);
    }
  });
}

namespace {
bool SyncUserDataToDevice(const UserDataPtr &user_data, const void *host_ptr, size_t size) {
  MS_EXCEPTION_IF_NULL(user_data);
  MS_EXCEPTION_IF_NULL(host_ptr);
  const auto &user_data_type = user_data->get<UserDataType>(kUserDataType);
  MS_EXCEPTION_IF_NULL(user_data_type);

  if (*user_data_type == UserDataType::kUserTypeHashTable) {
#if CUDA_VERSION > 11000 && defined(__linux__)
    auto key_type = user_data->get<TypeId>(kHashTableKeyType);
    auto value_type = user_data->get<TypeId>(kHashTableValueType);
    MS_EXCEPTION_IF_NULL(key_type);
    MS_EXCEPTION_IF_NULL(value_type);
    const auto &iter = hashtable_func_list.find({*key_type, *value_type});
    if (iter != hashtable_func_list.end()) {
      return std::get<kSyncFuncIndex>(iter->second)(user_data, host_ptr, size);
    } else {
      MS_LOG(EXCEPTION) << "Unsupported hash table type:" << *key_type << " and:" << *value_type;
    }
#else
    MS_LOG(EXCEPTION) << "Invalid platform or cuda version for gpu hash table.";
#endif
  }
  return true;
}
}  // namespace

void GPUDeviceAddress::ClearDeviceMemory() {
  std::lock_guard<std::mutex> lock(ptr_mutex_);
  if (GetDevicePtr() != nullptr && from_mem_pool()) {
    GPUMemoryAllocator::GetInstance().FreeTensorMem(GetDevicePtr());
    SetDevicePtr(nullptr);
  }
}

void GPUDeviceAddress::ClearUserData() {
  if (user_data() == nullptr || (!user_data()->has(kUserDataType))) {
    return;
  }

  auto user_data_type = user_data()->get<UserDataType>(kUserDataType);
  MS_EXCEPTION_IF_NULL(user_data_type);
  if (*user_data_type == UserDataType::kUserTypeHashTable) {
#if CUDA_VERSION > 11000 && defined(__linux__)
    auto key_type = user_data()->get<TypeId>(kHashTableKeyType);
    auto value_type = user_data()->get<TypeId>(kHashTableValueType);
    MS_EXCEPTION_IF_NULL(key_type);
    MS_EXCEPTION_IF_NULL(value_type);
    const auto &iter = hashtable_func_list.find({*key_type, *value_type});
    if (iter != hashtable_func_list.end()) {
      return std::get<kClearFuncIndex>(iter->second)(user_data());
    } else {
      MS_LOG(EXCEPTION) << "Unsupported hash table type:" << *key_type << " and:" << *value_type;
    }
#else
    MS_LOG(EXCEPTION) << "Invalid platform or cuda version for gpu hash table.";
#endif
  }
}

DeviceAddressPtr GPUDeviceAddress::CloneDeviceAddress() {
  auto clone_device_address = std::make_shared<GPUDeviceAddress>();
  DeviceAddress::CloneDeviceAddress(clone_device_address);
  return clone_device_address;
}

bool GPUDeviceAddress::SyncDeviceToHost(void *host_ptr, const void *device_ptr, size_t size,
                                        const std::string &device_name, uint32_t device_id, mindspore::Format format,
                                        const ShapeVector &shape, size_t stream_id,
                                        const UserDataPtr &user_data) const {
  MS_EXCEPTION_IF_NULL(host_ptr);
  MS_EXCEPTION_IF_NULL(device_ptr);
  auto stream = GPUDeviceManager::GetInstance().GetStream(stream_id);
  if (stream == nullptr) {
    stream = GPUDeviceManager::GetInstance().default_stream();
  }
  MS_ERROR_IF_NULL(stream);

  auto gpu_res_manager = HalResManager::GetInstance().GetOrCreateResManager({DeviceType::kGPU, device_id});
  MS_EXCEPTION_IF_NULL(gpu_res_manager);
  if (!gpu_res_manager->BindDeviceToCurrentThread(false)) {
    MS_LOG(WARNING) << "Bind device to current thread failed.";
  }

  if (stream_id != kDefaultStreamIndex) {
    auto default_stream = GPUDeviceManager::GetInstance().GetStream(kDefaultStreamIndex);
    CHECK_RET_WITH_RETURN_ERROR(CudaDriver::SyncStream(default_stream), "SyncStream 0 failed");
  }

  void *src_ptr = const_cast<void *>(device_ptr);
  CHECK_RET_WITH_RETURN_ERROR(CudaDriver::CopyDeviceMemToHostAsync(host_ptr, src_ptr, size, stream),
                              "CopyDeviceMemToHostAsync failed");
  CHECK_RET_WITH_RETURN_ERROR(CudaDriver::SyncStream(stream), "SyncStream failed");

  return true;
}

bool GPUDeviceAddress::SyncHostToDevice(void *device_ptr, const void *host_ptr, size_t size,
                                        const std::string &device_name, uint32_t device_id, mindspore::Format format,
                                        const ShapeVector &shape, size_t stream_id,
                                        const UserDataPtr &user_data) const {
  MS_EXCEPTION_IF_NULL(device_ptr);
  MS_EXCEPTION_IF_NULL(host_ptr);
  auto stream = GPUDeviceManager::GetInstance().GetStream(stream_id);
  if (stream == nullptr) {
    stream = GPUDeviceManager::GetInstance().default_stream();
  }
  MS_ERROR_IF_NULL(stream);

  auto gpu_res_manager = HalResManager::GetInstance().GetOrCreateResManager({DeviceType::kGPU, device_id});
  MS_EXCEPTION_IF_NULL(gpu_res_manager);
  if (!gpu_res_manager->BindDeviceToCurrentThread(false)) {
    MS_LOG(WARNING) << "Bind device to current thread failed.";
  }

  CHECK_RET_WITH_RETURN_ERROR(CudaDriver::CopyHostMemToDeviceAsync(device_ptr, host_ptr, size, stream),
                              "CopyHostMemToDeviceAsync failed");

  CHECK_RET_WITH_RETURN_ERROR(CudaDriver::SyncStream(stream), "SyncStream failed");

  return true;
}
}  // namespace gpu
}  // namespace device
}  // namespace mindspore
