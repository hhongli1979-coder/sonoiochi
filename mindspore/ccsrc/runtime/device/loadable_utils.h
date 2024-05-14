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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_LOADABLE_UTILS_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_LOADABLE_UTILS_H_

#include <memory>
#include <string>
#include "include/backend/device_address.h"
#include "runtime/device/loadable_device_address.h"
#include "runtime/hardware/device_context.h"
#include "runtime/hardware/device_context_manager.h"
namespace mindspore {
namespace device {
class BACKEND_EXPORT LoadableUtils {
 public:
  // Load data from host to device and free host memory
  static bool Load(DeviceAddress *device_address, size_t stream_id);

  // Move data to destination hardware and free resource on source hardware
  static bool MoveTo(const DeviceAddress *device_address, StorageType dest, bool async, size_t stream_id);

  static bool Wait(const DeviceAddress *device_address);

  static void SetLoadableStorageInfo(const DeviceAddress *device_address, const LoadableStorageInfo &storage_info);
  static LoadableStorageInfo GetLoadableStorageInfo(const LoadableDeviceAddressPtr &loadable_device_address);

  // Set host ptr data offloaded to
  static void SetOffloadPtr(const DeviceAddress *device_address, void *offload_ptr);

  // Return whether DeviceAddress has a valid ptr.
  static bool IsPtrValid(const DeviceAddress *device_address);

  // Load first if data is offloaded and return the device ptr.
  static void *GetValidPtr(DeviceAddress *device_address, size_t stream_id);

  static void Swap(DeviceAddress *device_address, DeviceAddress *other);

  static bool swappable(const DeviceAddress *device_address) {
    MS_EXCEPTION_IF_NULL(device_address);
    MS_EXCEPTION_IF_NULL(device_address->loadable_device_address());
    auto loadable_device_address = device_address->loadable_device_address();
    return loadable_device_address->swappable() &&
           !(loadable_device_address->status() == DeviceAddressStatus::kInDevice &&
             device_address->GetMutablePtr() == nullptr);
  }

  static void ReleaseResource(const DeviceAddress *device_address);

  static bool MoveToDevice(const DeviceAddress *device_address, bool async, size_t stream_id = kDefaultStreamIndex);
  static void SetDeviceEvent(const LoadableDeviceAddressPtr &loadable_device_address,
                             const std::shared_ptr<DeviceEvent> &device_event) {
    MS_EXCEPTION_IF_NULL(loadable_device_address);
    loadable_device_address->swap_event().device_event_ = device_event;
  }
  static DeviceContext *GetDeviceContext(const DeviceAddress *device_address) {
    MS_EXCEPTION_IF_NULL(device_address);
    DeviceContext *device_context = nullptr;
    device_context = DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
      {device_address->device_name(), device_address->device_id()});
    return device_context;
  }
  static bool MoveToHost(const DeviceAddress *device_address, bool async, size_t stream_id = kDefaultStreamIndex);
  static bool MoveToFile(const DeviceAddress *device_address, bool async, size_t stream_id = kDefaultStreamIndex);
  static bool CopyHostToFile(const DeviceAddress *device_address, const std::string &dst, const void *src, size_t size,
                             bool async);
  static bool CopyFileToHost(const DeviceAddress *device_address, void *dst, const std::string &src, size_t size,
                             bool async);
};
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_LOADABLE_UTILS_H_
