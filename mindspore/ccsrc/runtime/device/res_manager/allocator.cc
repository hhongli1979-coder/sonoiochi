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
#include "runtime/device/res_manager/allocator.h"
#include "ops_utils/op_constants.h"

namespace mindspore {
namespace device {
constexpr size_t kAlignBytes = 32;
constexpr int kMaxDeviceNum = 3;
static Allocator *g_allocator[kMaxDeviceNum];

void SetAllocator(DeviceType device_type, Allocator *alloc) { g_allocator[static_cast<int>(device_type)] = alloc; }

Allocator *GetAllocator(DeviceType device_target) {
  const auto &allocator = g_allocator[static_cast<int>(device_target)];
  MS_EXCEPTION_IF_NULL(allocator);
  return allocator;
}

size_t Allocator::GetCommonAlignSize(size_t input_size) {
  return ((input_size + kMemAlignSize + kAlignBytes - 1) / kMemAlignSize) * kMemAlignSize;
}

size_t Allocator::GetAvailableMemSize() {
  auto available_mem_size =
    memory_pool_->free_mem_size() + memory_pool_->TotalMemStatistics() - memory_pool_->TotalUsedMemStatistics();
  return available_mem_size;
}

}  // namespace device
}  // namespace mindspore