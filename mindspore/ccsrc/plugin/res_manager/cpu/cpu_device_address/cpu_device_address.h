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

#ifndef MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_CPU_CPU_DEVICE_ADDRESS_H_
#define MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_CPU_CPU_DEVICE_ADDRESS_H_

#include <string>
#include <vector>
#include <utility>
#include "plugin/res_manager/cpu/visible.h"
#include "common/device_address.h"
#include "ir/tensor_data.h"

namespace mindspore {
namespace device {
namespace cpu {
class CPU_RES_MANAGER_EXPORT CPUDeviceAddress : public DeviceAddress {
 public:
  CPUDeviceAddress(void *ptr, size_t size, const std::string &device_name) : DeviceAddress(ptr, size, device_name) {
    SetDevicePtrDeleter();
  }

  CPUDeviceAddress(void *ptr, size_t size, const string &format, TypeId type_id, const std::string &device_name)
      : DeviceAddress(ptr, size, format, type_id, device_name) {
    SetDevicePtrDeleter();
  }

  CPUDeviceAddress(void *ptr, size_t size, const std::string &format, TypeId type_id, const KernelWithIndex &node_index,
                   const std::string &device_name, uint32_t device_id)
      : DeviceAddress(ptr, size, format, type_id, node_index, device_name, device_id) {
    SetDevicePtrDeleter();
  }

  CPUDeviceAddress(void *ptr, size_t size, const std::string &format, TypeId type_id, const std::string &device_name,
                   uint32_t device_id)
      : DeviceAddress(ptr, size, format, type_id, device_name, device_id) {
    SetDevicePtrDeleter();
  }

  CPUDeviceAddress(void *ptr, size_t size, const ShapeVector &shape_vector, const Format &format, TypeId type_id,
                   const std::string &device_name, uint32_t device_id, uint32_t stream_id)
      : DeviceAddress(ptr, size, shape_vector, format, type_id, device_name, device_id, stream_id) {
    SetDevicePtrDeleter();
  }

  ~CPUDeviceAddress() = default;
  bool SyncDeviceToHost(void *host_ptr, const void *device_ptr, size_t size, const std::string &device_name,
                        uint32_t device_id, mindspore::Format format, const ShapeVector &shape, size_t stream_id,
                        const UserDataPtr &user_data = nullptr) const override;
};
}  // namespace cpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_CPU_CPU_DEVICE_ADDRESS_H_
