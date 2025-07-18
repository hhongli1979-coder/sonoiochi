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
#ifndef MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_ASCEND_ASCEND_ALLOCATOR_H_
#define MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_ASCEND_ASCEND_ALLOCATOR_H_

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <memory>
#include "plugin/res_manager/ascend/visible.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_memory_pool.h"
#include "runtime/device/res_manager/allocator.h"
#include "runtime/device/res_manager/swap_manager.h"

namespace mindspore {
namespace device {
namespace ascend {

class ASCEND_RES_MANAGER_EXPORT AscendAllocator : public Allocator {
 public:
  void Initialize() override;
  void Finalize() override;

  void *Alloc(size_t size, uint32_t stream_id = kDefaultStreamIndex) const override;
  void Free(void *address_ptr) const override;

  bool Alloc(DeviceAddress *const &address, uint32_t stream_id = UINT32_MAX) const override;
  void Free(DeviceAddress *const &address) const override;

  std::vector<void *> AllocateContinuousMemory(const std::vector<size_t> &size_list,
                                               uint32_t stream_id = kDefaultStreamIndex) const override;
  void FreePartMemorys(const std::vector<void *> &free_addrs, const std::vector<void *> &keep_addrs,
                       const std::vector<size_t> &keep_addr_sizes) const override;
  void DefragMemory() override;
  size_t GetMaxUsedMemorySize() const override;
  void ResetDynamicMemory() override;

  // Relevant function to manage memory statistics
  size_t GetTotalMemStatistics() const override;
  size_t GetTotalUsedMemStatistics() const override;
  size_t GetTotalIdleMemStatistics() const override;
  size_t GetTotalEagerFreeMemStatistics() const override;
  size_t GetUsedMemPeakStatistics() const override;
  size_t GetReservedMemPeakStatistics() const override;
  std::unordered_map<std::string, std::size_t> GetBlockCountsStatistics() const override;
  std::unordered_map<std::string, std::size_t> GetBlockUnitSizeStatistics() const override;
  std::unordered_map<DeviceMemPtr, std::unordered_map<std::string, size_t>> GetCommonMemBlocksInfoStatistics()
    const override;
  std::unordered_map<DeviceMemPtr, std::unordered_map<std::string, size_t>> GetPersistentMemBlocksInfoStatistics()
    const override;
  void ResetMaxMemoryReserved() override;
  void ResetMaxMemoryAllocated() override;
  size_t EmptyCache() override;

  void SwapIn(const void *host_ptr, void *device_ptr, size_t mem_size, void *stream) override;
  void SwapOut(const void *device_ptr, void *host_ptr, size_t mem_size, void *stream) override;

  std::pair<std::vector<size_t>, std::vector<size_t>> AllocDeviceMemoryForTensorList(
    const std::vector<tensor::TensorPtr> &tensor_list, bool enable_mem_align) override;

  // Override interface for multi stream event control.
  bool RecordEvent(int64_t task_id_on_stream, uint32_t user_stream_id,
                   const std::vector<std::pair<uint32_t, DeviceMemPtr>> &memory_stream_addresses,
                   const DeviceEventPtr &input_event) override;

  bool WaitEvent(int64_t task_id_on_stream, uint32_t user_stream_id, uint32_t memory_stream_id) override;

  bool WaitEvent(int64_t task_id_on_stream, uint32_t user_stream_id) override;

  bool SyncAllEvents() override;

  void *AllocateStaticMemory(size_t size, uint32_t stream_id) const;

 protected:
  uint8_t *MallocStaticMem(size_t size, bool communication_mem, uint32_t graph_id) override;
  uint8_t *MallocDynamicMem(size_t size, bool communication_mem) override;

 private:
  bool AllocateForHete(DeviceAddress *const &address, mindspore::HeterogeneousInfoPtr hete_info) const;
  void FreeForHete(mindspore::HeterogeneousInfoPtr hete_info) const;

  uint32_t device_id_{0};
  std::shared_ptr<SwapManager> swap_manager_{nullptr};
  bool enable_memory_tracker_{false};
};

}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_ASCEND_ASCEND_ALLOCATOR_H_
