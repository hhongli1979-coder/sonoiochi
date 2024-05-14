/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_LOADABLE_DEVICE_ADDRESS_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_LOADABLE_DEVICE_ADDRESS_H_

#include <memory>
#include <string>
#include <mutex>
#include "ir/device_event.h"
namespace mindspore {
namespace device {
enum class DeviceAddressStatus {
  kInDevice,
  kInHost,
  kInFile,
  kInDeviceToHost,
  kInHostToDevice,
  kInHostToFile,
  kInFileToHost
};
struct LoadableStorageInfo {
  void *host_ptr_{nullptr};
  std::string file_name_{""};
  bool host_ptr_mutable_{true};
  bool file_name_mutable_{true};
};
using AsyncIOToken = size_t;
constexpr AsyncIOToken kLoadableInvalidAsyncIOToken = 0;
enum class StorageType { kDevice, kHost, kFile };
struct SwapEvent {
  bool NeedWait() const {
    return aio_token_ != kLoadableInvalidAsyncIOToken || (device_event_ != nullptr && device_event_->NeedWait());
  }
  AsyncIOToken aio_token_{kLoadableInvalidAsyncIOToken};
  std::shared_ptr<DeviceEvent> device_event_{nullptr};
};
using SwapEventPtr = std::shared_ptr<SwapEvent>;

// LoadableDeviceAddress provide the ability to offload data on device to ddr or disk and load it back later.
struct LoadableDeviceAddress {
 public:
  void set_status(DeviceAddressStatus status) { status_ = status; }
  DeviceAddressStatus status() const { return status_; }
  void set_swappable(bool swappable) { swappable_ = swappable; }
  bool swappable() const { return swappable_; }
  void set_offload_ptr(void *offload_ptr) { offload_ptr_ = offload_ptr; }
  void *offload_ptr() const { return offload_ptr_; }
  void set_loadable_storage_info(const LoadableStorageInfo &loadable_storage_info) {
    loadable_storage_info_ = loadable_storage_info;
  }
  LoadableStorageInfo &loadable_storage_info() const { return loadable_storage_info_; }
  void set_swap_event(const SwapEvent &swap_event) { swap_event_ = swap_event; }
  SwapEvent &swap_event() const { return swap_event_; }

  bool mem_offloaded() const { return mem_offloaded_; }
  void set_mem_offloaded(bool mem_offloaded) { mem_offloaded_ = mem_offloaded; }

  // Thread lock for ptr_.
  mutable std::recursive_mutex ptr_mutex_;

 private:
  bool swappable_{false};
  bool mem_offloaded_{false};
  // The flag identify where data is stored
  mutable DeviceAddressStatus status_{DeviceAddressStatus::kInDevice};
  void *offload_ptr_{nullptr};
  mutable SwapEvent swap_event_;
  mutable LoadableStorageInfo loadable_storage_info_;
};
using LoadableDeviceAddressPtr = std::shared_ptr<LoadableDeviceAddress>;
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_LOADABLE_DEVICE_ADDRESS_H_
