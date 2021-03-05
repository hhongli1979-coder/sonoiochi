/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "runtime/device/gpu/gpu_launch_kernel.h"

#include <memory>
#include "utils/ms_context.h"
#include "runtime/device/gpu/gpu_memory_allocator.h"
#include "runtime/device/gpu/gpu_device_manager.h"
#include "frontend/parallel/context.h"

namespace {
const size_t kCommunicationMemAlignSize = 16;
size_t AlignMemorySize(size_t size) {
  if (size == 0) {
    return kCommunicationMemAlignSize;
  }
  return ((size + kCommunicationMemAlignSize - 1) / kCommunicationMemAlignSize) * kCommunicationMemAlignSize;
}
}  // namespace

namespace mindspore::device::gpu {
kernel::AddressPtr GPULaunchKernel::ObtainKernelInput() {
  auto parallel_context = parallel::ParallelContext::GetInstance();
  MS_EXCEPTION_IF_NULL(parallel_context);
  auto device_num = parallel_context->device_num();
  temp = 1.0 / device_num;
  auto input_size = 0;
  auto iter = type_map.find(dtype_);
  if (iter != type_map.end()) {
    input_size = AlignMemorySize(iter->second * 1);
  }
  input_addr_ = static_cast<uint8_t *>(GPUMemoryAllocator::GetInstance().AllocTensorMem(input_size));
  if (!GPUDeviceManager::GetInstance().CopyHostMemToDeviceAsync(input_addr_, &temp, iter->second, stream_)) {
    MS_LOG(EXCEPTION) << "Copy memory failed";
  }
  kernel::AddressPtr input = std::make_shared<kernel::Address>();
  input->addr = input_addr_;
  input->size = input_size;
  return input;
}

kernel::AddressPtr GPULaunchKernel::ObtainKernelOutput(size_t output_size) {
  auto output_size_ = AlignMemorySize(output_size);
  output_addr_ = static_cast<uint8_t *>(GPUMemoryAllocator::GetInstance().AllocTensorMem(output_size_));
  kernel::AddressPtr output = std::make_shared<kernel::Address>();
  MS_EXCEPTION_IF_NULL(output);
  output->addr = output_addr_;
  MS_EXCEPTION_IF_NULL(output->addr);
  output->size = output_size_;
  return output;
}
}  // namespace mindspore::device::gpu
