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
void CPUAllocator::Initialize() {
  memory_pool_ = &CPUMemoryPool::GetInstance();
  MS_EXCEPTION_IF_NULL(memory_pool_);
}

void CPUAllocator::Finalize() {
  if (memory_pool_ != nullptr) {
    memory_pool_->ReleaseDeviceRes();
  }
}

CPUAllocator::~CPUAllocator() { MemFree(); }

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

void CPUAllocator::ResetDynamicMemory() {
  // don't free, for multi graph
  for (auto &&iter : dynamic_mem_) {
    cached_mem_[iter.first] = iter.second;
  }
  dynamic_mem_.clear();
}

void *CPUAllocator::StaticMemMalloc(size_t mem_size) {
  auto ptr = MemMalloc(mem_size);
  if (ptr != nullptr) {
    static_mem_[ptr] = mem_size;
    return ptr;
  } else {
    MS_LOG(EXCEPTION) << "Malloc memory failed: size " << mem_size;
  }
}

uint8_t *CPUAllocator::MallocStaticMem(size_t size, bool, uint32_t) {
  auto ptr = MemMalloc(size);
  static_mem_[ptr] = size;
  return ptr;
}

uint8_t *CPUAllocator::MallocDynamicMem(size_t size, bool) {
  void *ptr = nullptr;
  size_t min_size = 0;
  // first find the smallest cached_mem_ which fits the size
  for (auto &&iter : cached_mem_) {
    if (iter.second >= size) {
      if (min_size == 0 || iter.second < min_size) {
        ptr = iter.first;
        min_size = iter.second;
      }
    }
  }
  if (ptr != nullptr) {
    if (memset_s(ptr, size, 0, size) != EOK) {
      free(ptr);
      MS_LOG(EXCEPTION) << "Failed to init memory.";
    }
    dynamic_mem_[ptr] = min_size;
    (void)cached_mem_.erase(ptr);
    return reinterpret_cast<uint8_t *>(ptr);
  }
  // if not found, malloc
  auto new_ptr = MemMalloc(size);
  dynamic_mem_[new_ptr] = size;
  return new_ptr;
}

void CPUAllocator::MemFree(void *ptr) {
  auto iter = static_mem_.find(ptr);
  if (iter != static_mem_.end()) {
    (void)static_mem_.erase(iter);
    auto block_iter = mem_block_map_.find(ptr);
    if (block_iter != mem_block_map_.end()) {
      (void)mem_block_map_.erase(block_iter);
    }
  }
}

uint8_t *CPUAllocator::MemMalloc(size_t size) {
  auto block = std::make_shared<std::vector<uint8_t>>();
  try {
    block->resize(size, 0);
    auto ptr = block->data();
    mem_block_map_[ptr] = block;
    return ptr;
  } catch (const std::exception &e) {
    MS_LOG(EXCEPTION) << "Malloc memory failed: size " << size;
  }
}

void CPUAllocator::MemFree() noexcept {
  if (mem_ptr_ != nullptr) {
    mem_ptr_ = nullptr;
    mem_size_ = 0;
  }
  static_mem_.clear();
  dynamic_mem_.clear();
  cached_mem_.clear();
  mem_block_map_.clear();
}

static CPUAllocator g_cpu_allocator;

REGISTER_ALLOCATOR(DeviceType::kCPU, &g_cpu_allocator)
}  // namespace cpu
}  // namespace device
}  // namespace mindspore
