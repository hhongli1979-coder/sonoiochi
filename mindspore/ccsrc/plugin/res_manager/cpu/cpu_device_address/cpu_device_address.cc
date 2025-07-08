/**
 * Copyright 2019-2025 Huawei Technologies Co., Ltd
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
#include "plugin/res_manager/cpu/cpu_device_address/cpu_device_address.h"
#include <vector>
#include <memory>
#include "runtime/device/res_manager/utils/convert_tensor_utils.h"
#include "plugin/res_manager/cpu/cpu_mem_manager/cpu_memory_pool.h"
#include "plugin/res_manager/cpu/cpu_mem_manager/cpu_hash_table_util.h"
#include "include/backend/debug/data_dump/dump_json_parser.h"

namespace mindspore {
namespace device {
namespace cpu {
void CPUDeviceAddress::SetDevicePtrDeleter() {
  if (address_common_ == nullptr || address_common_->pointer_ref_count_ == nullptr) {
    return;
  }
  address_common_->pointer_ref_count_->set_deleter([](void *ptr, bool from_mem_pool) {
    if (ptr != nullptr && from_mem_pool) {
      CPUMemoryPool::GetInstance().FreeTensorMem(ptr);
    }
  });
}

void CPUDeviceAddress::ClearDeviceMemory() {
  if (GetDevicePtr() == nullptr) {
    return;
  }
  if (from_mem_pool()) {
    CPUMemoryPool::GetInstance().FreeTensorMem(GetDevicePtr());
    SetDevicePtr(nullptr);
  }
}

void CPUDeviceAddress::ClearUserData() {
  if (user_data() == nullptr) {
    return;
  }
  auto user_data_type = user_data()->get<UserDataType>(kUserDataType);
  if (user_data_type == nullptr) {
    return;
  }
  if (*user_data_type == UserDataType::kUserTypeHashTable) {
    auto key_type = user_data()->get<TypeId>(kHashTableKeyType);
    auto value_type = user_data()->get<TypeId>(kHashTableValueType);
    MS_EXCEPTION_IF_NULL(key_type);
    MS_EXCEPTION_IF_NULL(value_type);
    const auto &iter = cpu_hash_table_funcs.find({*key_type, *value_type});
    if (iter != cpu_hash_table_funcs.end()) {
      // Clear CPU hash table.
      return std::get<kClearFuncIndex>(iter->second)(user_data());
    } else {
      MS_LOG(EXCEPTION) << "Unsupported hash table type:" << *key_type << " and:" << *value_type;
    }
  }
}

DeviceAddressPtr CPUDeviceAddress::CloneDeviceAddress() {
  auto clone_device_address = std::make_shared<CPUDeviceAddress>();
  DeviceAddress::CloneDeviceAddress(clone_device_address);
  return clone_device_address;
}

bool CPUDeviceAddress::SyncDeviceToHost(void *host_ptr, const void *device_ptr, size_t size,
                                        const std::string &device_name, uint32_t device_id, mindspore::Format format,
                                        const ShapeVector &shape, size_t stream_id,
                                        const UserDataPtr &user_data) const {
  MS_EXCEPTION_IF_NULL(host_ptr);
  MS_EXCEPTION_IF_NULL(device_ptr);

  // For the CPU, device is the Host side, use memcpy_s to copy data.
  auto ret = memcpy_s(host_ptr, size, device_ptr, size);
  if (ret != EOK) {
    MS_LOG(ERROR) << "Memcpy for sync device memory to host side failed, errno[" << ret << "]";
    return false;
  }

  return true;
}

bool CPUDeviceAddress::SyncHostToDevice(void *device_ptr, const void *host_ptr, size_t size,
                                        const std::string &device_name, uint32_t device_id, mindspore::Format format,
                                        const ShapeVector &shape, size_t stream_id,
                                        const UserDataPtr &user_data) const {
  MS_EXCEPTION_IF_NULL(device_ptr);
  MS_EXCEPTION_IF_NULL(host_ptr);

  // For the CPU, device is the Host side, use memcpy_s to copy data.
  auto ret = memcpy_s(device_ptr, size, host_ptr, size);
  if (ret != EOK) {
    MS_LOG(ERROR) << "Memcpy for sync host memory to device side failed, errno[" << ret << "]";
    return false;
  }

  return true;
}
}  // namespace cpu
}  // namespace device
}  // namespace mindspore
