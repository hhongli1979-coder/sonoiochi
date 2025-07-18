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
#ifndef MINDSPORE_CCSR_RUNTIME_DEVICE_RES_MANAGER_ALLOCATOR_H_
#define MINDSPORE_CCSR_RUNTIME_DEVICE_RES_MANAGER_ALLOCATOR_H_

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <memory>
#include "common/device_address.h"
#include "common/device_type.h"
#include "include/backend/mem_reuse/dynamic_mem_pool.h"
#include "include/backend/mem_reuse/mem_tracker.h"
#include "runtime/device/res_manager/utils/visible.h"
#include "runtime/device/res_manager/hal_res_manager.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace device {
class RES_EXPORT Allocator {
 public:
  Allocator() = default;
  virtual ~Allocator() = default;

  virtual void Initialize() {}
  virtual void Finalize() {}

  virtual void *Alloc(size_t size, uint32_t stream_id = kDefaultStreamIndex) const = 0;
  virtual void Free(void *address_ptr) const = 0;

  // Relevant function to allocate and free device memory of DeviceAddress.
  virtual bool Alloc(DeviceAddress *const &address, uint32_t stream_id = UINT32_MAX) const;

  virtual void Free(DeviceAddress *const &address) const;

  virtual std::vector<void *> AllocateContinuousMemory(const std::vector<size_t> &size_list,
                                                       uint32_t stream_id = kDefaultStreamIndex) const {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
  }

  virtual void FreePartMemorys(const std::vector<void *> &free_addrs, const std::vector<void *> &keep_addrs,
                               const std::vector<size_t> &keep_addr_sizes) const {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
  }
  virtual void DefragMemory() {}
  virtual size_t GetMaxUsedMemorySize() const { return 0; }
  virtual void ResetDynamicMemory() {}

  // Relevant function to manage memory statistics
  virtual size_t GetTotalMemStatistics() const { return 0; }
  virtual size_t GetTotalUsedMemStatistics() const { return 0; }
  virtual size_t GetTotalIdleMemStatistics() const { return 0; }
  virtual size_t GetTotalEagerFreeMemStatistics() const { return 0; }
  virtual size_t GetUsedMemPeakStatistics() const { return 0; }
  virtual size_t GetReservedMemPeakStatistics() const { return 0; }
  virtual std::unordered_map<std::string, std::size_t> GetBlockCountsStatistics() const { return {}; }
  virtual std::unordered_map<std::string, std::size_t> GetBlockUnitSizeStatistics() const { return {}; }
  virtual std::unordered_map<DeviceMemPtr, std::unordered_map<std::string, size_t>> GetCommonMemBlocksInfoStatistics()
    const {
    return {};
  }
  virtual std::unordered_map<DeviceMemPtr, std::unordered_map<std::string, size_t>>
  GetPersistentMemBlocksInfoStatistics() const {
    return {};
  }
  virtual void ResetMaxMemoryReserved() {}
  virtual void ResetMaxMemoryAllocated() {}
  virtual size_t EmptyCache() { return -1L; }
  virtual void SwapIn(const void *host_ptr, void *device_ptr, size_t mem_size, void *stream) {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
    return;
  }
  virtual void SwapOut(const void *device_ptr, void *host_ptr, size_t mem_size, void *stream) {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
    return;
  }

  virtual std::pair<std::vector<size_t>, std::vector<size_t>> AllocDeviceMemoryForTensorList(
    const std::vector<tensor::TensorPtr> &tensor_list, bool enable_mem_align) {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
  }

  // Interface for multi stream event control.
  virtual bool RecordEvent(int64_t task_id_on_stream, uint32_t user_stream_id,
                           const std::vector<std::pair<uint32_t, DeviceMemPtr>> &memory_stream_addresses,
                           const DeviceEventPtr &input_event) {
    return false;
  }
  virtual bool WaitEvent(int64_t task_id_on_stream, uint32_t user_stream_id, uint32_t memory_stream_id) {
    return false;
  }
  virtual bool WaitEvent(int64_t task_id_on_stream, uint32_t user_stream_id) { return false; }
  virtual bool SyncAllEvents() { return false; }
  static size_t GetCommonAlignSize(size_t input_size);
  static size_t GetCommunicationAlignSize(size_t input_size);

  void set_memory_pool(DynamicMemPool *mem_pool) { memory_pool_ = mem_pool; }
  size_t GetAvailableMemSize();

  uint8_t *MallocOutputMem(const AnfNodePtr &node, size_t index, MemType type, size_t size,
                           const DeviceAddressPtr &address, bool comm_mem);
  uint8_t *MallocWorkSpaceMem(const AnfNodePtr &node, size_t index, MemType type, size_t size);
  uint8_t *MallocWorkSpaceMem(size_t size);
  virtual uint8_t *MallocMem(MemType type, size_t size, const DeviceAddressPtr &address, uint32_t graph_id);
  virtual uint8_t *MallocMem(MemType type, size_t size, const DeviceAddressPtr &address) {
    return MallocMem(type, size, address, kInvalidGraphId);
  }

 protected:
  virtual uint8_t *MallocStaticMem(size_t size, bool communication_mem, uint32_t graph_id) = 0;
  virtual uint8_t *MallocStaticMem(size_t size, bool communication_mem) {
    return MallocStaticMem(size, communication_mem, kInvalidGraphId);
  }
  virtual uint8_t *MallocDynamicMem(size_t size, bool communication_mem);

  DynamicMemPool *memory_pool_{nullptr};
};

RES_EXPORT void SetAllocator(DeviceType device_type, Allocator *alloc);
RES_EXPORT Allocator *GetAllocator(DeviceType device_type = DeviceType::kUnknown);

template <DeviceType t>
struct RES_EXPORT AllocatorRegister {
  explicit AllocatorRegister(Allocator *alloc) { SetAllocator(t, alloc); }
};

#define REGISTER_ALLOCATOR(t, f)                       \
  namespace {                                          \
  static AllocatorRegister<t> g_allocator_register(f); \
  }

}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSR_RUNTIME_DEVICE_RES_MANAGER_ALLOCATOR_H_
