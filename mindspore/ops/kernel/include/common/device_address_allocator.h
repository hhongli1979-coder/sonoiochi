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

#ifndef MINDSPORE_OPS_KERNEL_INCLUDE_COMMON_DEVICE_ADDRESS_ALLOCATOR_H_
#define MINDSPORE_OPS_KERNEL_INCLUDE_COMMON_DEVICE_ADDRESS_ALLOCATOR_H_

#include <string>
#include <map>
#include <functional>
#include <utility>
#include "common/device_address.h"
#include "mindapi/base/macros.h"
#include "ir/device_type.h"

namespace mindspore {
using DeviceAddressAllocator = std::function<bool(void *, uint32_t)>;

MS_CORE_API void SetDeviceAddressAllocator(device::DeviceType device_type, DeviceAddressAllocator &&allocator);
MS_CORE_API DeviceAddressAllocator GetDeviceAddressAllocator(device::DeviceType device_type);

template <device::DeviceType T>
struct DeviceAddressAllocatorRegister {
  explicit DeviceAddressAllocatorRegister(DeviceAddressAllocator &&allocator) {
    SetDeviceAddressAllocator(T, std::move(allocator));
  }
};

#define REG_DEVICE_ADDRESS_ALLOCATOR(device_type, allocator)                          \
  namespace {                                                                         \
  static DeviceAddressAllocatorRegister<device_type> g_allocator_register(allocator); \
  }

}  // namespace mindspore

#endif  // MINDSPORE_OPS_KERNEL_INCLUDE_COMMON_DEVICE_ADDRESS_ALLOCATOR_H_
