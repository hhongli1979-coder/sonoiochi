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

#include "runtime/device/ascend/ascend_launch_kernel.h"

#include <memory>
#include "runtime/mem.h"
#include "runtime/device/kernel_runtime_manager.h"
#include "utils/ms_context.h"
#include "frontend/parallel/context.h"

namespace {
const uint64_t kMemAlignSize = 512;
size_t GetCommonAlignSize(size_t input_size) {
  return (input_size + kMemAlignSize + 31) / kMemAlignSize * kMemAlignSize;
}
}  // namespace

namespace mindspore::device::ascend {
kernel::AddressPtr AscendLaunchKernel::ObtainKernelInput() {
  auto parallel_context = parallel::ParallelContext::GetInstance();
  MS_EXCEPTION_IF_NULL(parallel_context);
  auto device_num = parallel_context->device_num();
  temp = 1.0 / device_num;
  auto input_size = 0;
  auto iter = type_map.find(dtype_);
  if (iter != type_map.end()) {
    input_size = GetCommonAlignSize(iter->second * 1);
  }
  // obtain runtime_instance
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto runtime_instance = device::KernelRuntimeManager::Instance().GetKernelRuntime(kAscendDevice, device_id);
  MS_EXCEPTION_IF_NULL(runtime_instance);
  input_addr_ = runtime_instance->MallocCommunicationMemFromMemPool(input_size);
  auto ret = rtMemcpyAsync(input_addr_, input_size, &temp, iter->second, RT_MEMCPY_HOST_TO_DEVICE, stream_);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "launch rtMemcpyAsync failed, ret:" << ret;
  }
  kernel::AddressPtr input = std::make_shared<kernel::Address>();
  input->addr = input_addr_;
  input->size = input_size;
  return input;
}

kernel::AddressPtr AscendLaunchKernel::ObtainKernelOutput(size_t output_size) {
  // obtain runtime_instance
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto runtime_instance = device::KernelRuntimeManager::Instance().GetKernelRuntime(kAscendDevice, device_id);
  MS_EXCEPTION_IF_NULL(runtime_instance);
  auto output_size_ = GetCommonAlignSize(output_size);
  output_addr_ = runtime_instance->MallocCommunicationMemFromMemPool(output_size_);
  kernel::AddressPtr output = std::make_shared<kernel::Address>();
  MS_EXCEPTION_IF_NULL(output);
  output->addr = output_addr_;
  MS_EXCEPTION_IF_NULL(output->addr);
  output->size = output_size_;
  return output;
}
}  // namespace mindspore::device::ascend
