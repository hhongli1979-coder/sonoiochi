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

#include "plugin/res_manager/cpu/cpu_allocator.h"
#include "plugin/res_manager/cpu/cpu_mem_manager/cpu_memory_pool.h"
#include "runtime/device/res_manager/tensor_array.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace cpu {
void CPUAllocator::Initialize() { memory_pool_ = &CPUMemoryPool::GetInstance(); }

void CPUAllocator::Finalize() { memory_pool_->ReleaseDeviceRes(); }

void *CPUAllocator::Alloc(size_t size, uint32_t stream_id) const {
  return memory_pool_->AllocTensorMem(size, false, false, stream_id);
}

void CPUAllocator::Free(void *address_ptr) const {
  MS_EXCEPTION_IF_NULL(address_ptr);
  memory_pool_->FreeTensorMem(address_ptr);
}

std::vector<void *> CPUAllocator::AllocateContinuousMemory(const std::vector<size_t> &size_list,
                                                           uint32_t stream_id) const {
  return memory_pool_->AllocContinuousTensorMem(size_list, stream_id);
}

std::pair<std::vector<size_t>, std::vector<size_t>> CPUAllocator::AllocDeviceMemoryForTensorList(
  const std::vector<tensor::TensorPtr> &tensor_list, bool enable_mem_align) {
  std::vector<size_t> before_padding_sizes = GetUniqueTensorListSize(tensor_list);
  std::vector<size_t> after_padding_sizes = before_padding_sizes;
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  ResKey res_key{GetDeviceTypeByName(device_name), device_id};
  auto res_manager = HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);

  auto stream_id = res_manager->DefaultStream();
  auto device_ptr_list = AllocateContinuousMemory(before_padding_sizes, stream_id);
  for (size_t i = 0; i < after_padding_sizes.size(); ++i) {
    errno_t ret = memset_s(device_ptr_list[i], after_padding_sizes[i], 0, after_padding_sizes[i]);
    if (ret != EOK) {
      MS_LOG(EXCEPTION) << "Memset failed.";
    }
    MS_LOG(DEBUG) << "Clear ptr:" << device_ptr_list[i] << ", size:" << after_padding_sizes[i];
  }

  // create device for all tensor in tensor list
  for (size_t i = 0; i < tensor_list.size(); ++i) {
    const auto &tensor = tensor_list[i];
    const auto &ptr = device_ptr_list[i];
    auto device_address =
      res_manager->CreateDeviceAddress(ptr, before_padding_sizes[i], tensor->shape(), Format::DEFAULT_FORMAT,
                                       tensor->data_type(), device_name, device_id, stream_id);
    MS_LOG(DEBUG) << "Create DeviceAddress, ptr:" << ptr << ", size:" << before_padding_sizes[i]
                  << ", shape:" << tensor->shape() << ", data_type:" << TypeIdToString(tensor->data_type());
    MS_EXCEPTION_IF_NULL(device_address);
    if (tensor->device_address() == nullptr) {
      device_address->SyncHostToDevice(before_padding_sizes[i], tensor->data_c());
    } else {
      device_address->SyncDeviceToDevice(tensor->device_address().get());
    }
    tensor->set_device_address(device_address);
  }
  return std::make_pair(before_padding_sizes, after_padding_sizes);
}
}  // namespace cpu
}  // namespace device
}  // namespace mindspore