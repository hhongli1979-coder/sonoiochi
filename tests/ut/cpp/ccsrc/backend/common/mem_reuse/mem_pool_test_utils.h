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
#ifndef MINDSPORE_UT_MEM_POOL_TEST_UTILS_H
#define MINDSPORE_UT_MEM_POOL_TEST_UTILS_H

#include "include/runtime/memory/mem_pool/abstract_dynamic_mem_pool.h"
#include "plugin/ascend/res_manager/ascend_res_manager.h"
#include "plugin/cpu/res_manager/cpu_res_manager.h"
#include "gmock/gmock.h"

namespace mindspore::device {
class LinearDynamicMemPool : public AbstractDynamicMemPool {
 public:
  LinearDynamicMemPool() { SetEnableVmm(true); }
  ~LinearDynamicMemPool() override = default;

  MOCK_METHOD(bool, RecordEvent,
              (int64_t task_id_on_stream, uint32_t user_stream_id,
               (const std::vector<std::pair<uint32_t, DeviceMemPtr>> &)memory_stream_addresses,
               const DeviceEventPtr &event),
              (override));
  MOCK_METHOD(bool, WaitEvent, (int64_t task_id_on_stream, uint32_t user_stream_id, uint32_t memory_stream_id),
              (override));
  MOCK_METHOD(bool, WaitEvent, (int64_t task_id_on_stream, uint32_t memory_stream_id), (override));
  MOCK_METHOD(bool, SyncAllEvents, (), (override));

  // Keep the original implementation for other methods
  size_t AllocDeviceMem(size_t size, DeviceMemPtr *addr) override {
    static size_t base_addr = 0;
    *addr = (void *)base_addr;
    alloc_infos_[*addr] = size;
    base_addr += size;
    return size;
  }

  bool FreeDeviceMem(const DeviceMemPtr &addr) override {
    auto &&iter = alloc_infos_.find(addr);
    if (iter == alloc_infos_.end()) {
      return false;
    }
    alloc_infos_.erase(iter);
    return true;
  }

  size_t MmapDeviceMem(const size_t size, const DeviceMemPtr addr) override {
    vmm_mmap_size_ += size;
    return size;
  }

  size_t GetMaxUsedMemSize() const override { return SIZE_MAX; }

  size_t GetVmmUsedMemSize() const override { return vmm_mmap_size_; }

  size_t free_mem_size() override { return SIZE_MAX; }

  uint64_t total_mem_size() const override {
    // when enable eager free, this size effect block size, use small size.
    return 1 << 30;
  }

  size_t ReservedMemorySize() {
    size_t reserved_memory_size = 0;
    for (auto &alloc_info : alloc_infos_) {
      reserved_memory_size += alloc_info.second;
    }
    return reserved_memory_size;
  }

 protected:
  // The related interface of device memory eager free.
  const bool IsEnableEagerFree() const override { return false; }

  const bool SyncAllStreams() override { return true; }
  size_t AllocDeviceMemByEagerFree(size_t size, DeviceMemPtr *addr) override { return AllocDeviceMem(size, addr); }

  size_t FreeDeviceMemByEagerFree(const DeviceMemPtr addr, const size_t size) override { return size; }

 private:
  size_t vmm_mmap_size_{0};
  std::map<void *, size_t> alloc_infos_;
};

namespace ascend {
class MockAscendResManager : public AscendResManager {
 public:
  MockAscendResManager() = default;
  ~MockAscendResManager() override = default;

  DynamicMemPool *GetMemoryPool() override {
    if (memory_pool_ == nullptr) {
      memory_pool_ = std::make_shared<LinearDynamicMemPool>();
    }
    return memory_pool_.get();
  }

  // Helper function to access the mock memory pool
  std::shared_ptr<LinearDynamicMemPool> GetMockMemoryPool() const {
    return std::dynamic_pointer_cast<LinearDynamicMemPool>(memory_pool_);
  }

 private:
  std::shared_ptr<DynamicMemPool> memory_pool_{nullptr};
};
}  // namespace ascend
}  // namespace mindspore::device
#endif  // MINDSPORE_UT_MEM_POOL_TEST_UTILS_H
