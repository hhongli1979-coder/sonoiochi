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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_DEVICE_ADDRESS_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_DEVICE_ADDRESS_H_

#include <string>
#include <vector>
#include <memory>
#include "common/device_address.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_memory_pool.h"
#include "ir/dtype.h"
#include "utils/shape_utils.h"
#include "acl/acl_rt.h"

namespace mindspore {
namespace device {
class LaunchKernel;
namespace ascend {
class ASCEND_RES_MANAGER_EXPORT AscendDeviceAddress : public DeviceAddress {
 public:
  AscendDeviceAddress() : DeviceAddress() { SetDevicePtrDeleter(); }
  explicit AscendDeviceAddress(void *ptr, size_t size) : DeviceAddress(ptr, size) { SetDevicePtrDeleter(); }
  explicit AscendDeviceAddress(void *ptr, size_t size, const std::string &device_name, uint32_t device_id)
      : DeviceAddress(ptr, size, device_name, device_id) {
    SetDevicePtrDeleter();
  }
  explicit AscendDeviceAddress(void *ptr, size_t size, const std::string &format, TypeId type_id,
                               const std::string &device_name, uint32_t device_id)
      : DeviceAddress(ptr, size, format, type_id, device_name, device_id) {
    SetDevicePtrDeleter();
  }
  AscendDeviceAddress(void *ptr, size_t size, const ShapeVector &shape_vector, const Format &format, TypeId type_id,
                      const std::string &device_name, uint32_t device_id, uint32_t stream_id)
      : DeviceAddress(ptr, size, shape_vector, format, type_id, device_name, device_id, stream_id) {
    SetDevicePtrDeleter();
  }
  explicit AscendDeviceAddress(void *ptr, size_t size, const std::string &format, TypeId type_id,
                               const KernelWithIndex &node_index, const std::string &device_name, uint32_t device_id)
      : DeviceAddress(ptr, size, format, type_id, node_index, device_name, device_id) {
    SetDevicePtrDeleter();
  }
  explicit AscendDeviceAddress(void *ptr, size_t size, const std::string &format, TypeId type_id)
      : DeviceAddress(ptr, size, format, type_id) {
    SetDevicePtrDeleter();
  }
  ~AscendDeviceAddress() override = default;

  DeviceAddressPtr CloneDeviceAddress() override;

  void ClearDeviceMemory() override;

  bool SyncDeviceToHost(void *host_ptr, const void *device_ptr, size_t size, const std::string &device_name,
                        uint32_t device_id, mindspore::Format format, const ShapeVector &shape, size_t stream_id,
                        const UserDataPtr &user_data = nullptr) const override;

  bool SyncHostToDevice(void *device_ptr, const void *host_ptr, size_t size, const std::string &device_name,
                        uint32_t device_id, mindspore::Format format, const ShapeVector &shape, size_t stream_id,
                        const UserDataPtr &user_data = nullptr) const override;

 private:
  friend class AscendResManager;

  // Set a device pointer destructor to kernel tensor, used to release resource reclaiming of the device pointer
  // automatically when DeviceAddress destructed.
  void SetDevicePtrDeleter();
};
using AscendDeviceAddressPtr = std::shared_ptr<AscendDeviceAddress>;
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_DEVICE_ADDRESS_H_
