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

#include "common/device_address_allocator.h"
#include "utils/log_adapter.h"

namespace mindspore {
constexpr int kMaxDeviceNum = 3;
static std::array<DeviceAddressAllocator, kMaxDeviceNum> g_device_address_allocators;

void SetDeviceAddressAllocator(device::DeviceType device_type, DeviceAddressAllocator &&allocator) {
  g_device_address_allocators[static_cast<int>(device_type)] = std::move(allocator);
}

DeviceAddressAllocator GetDeviceAddressAllocator(device::DeviceType device_type) {
  auto allocator = g_device_address_allocators[static_cast<int>(device_type)];
  MS_EXCEPTION_IF_NULL(allocator);
  return allocator;
}

}  // namespace mindspore
