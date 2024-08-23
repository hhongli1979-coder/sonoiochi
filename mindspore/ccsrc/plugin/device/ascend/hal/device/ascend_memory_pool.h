/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_MEMORY_POOL_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_MEMORY_POOL_H_

#include <atomic>
#include <memory>
#include <string>

#include "utils/hash_map.h"
#include "utils/ms_context.h"
#include "utils/ms_utils.h"

#include "include/backend/mem_reuse/abstract_dynamic_mem_pool.h"
#include "include/backend/mem_reuse/enhanced_dynamic_mem_pool.h"
#include "include/backend/mem_reuse/mem_dynamic_allocator.h"
#include "plugin/device/ascend/hal/device/abstract_ascend_memory_pool.h"

namespace mindspore {
namespace device {
namespace ascend {
class DefaultAscendMemoryPool : public AbstractAscendMemoryPool, public AbstractDynamicMemPool {
 public:
  DefaultAscendMemoryPool();
  DefaultAscendMemoryPool(const DefaultAscendMemoryPool &) = delete;
  DefaultAscendMemoryPool &operator=(const DefaultAscendMemoryPool &) = delete;
  ~DefaultAscendMemoryPool() override = default;

  std::string GetMemoryPoolType() const override { return "DefaultAscendMemoryPool"; }

  DeviceMemPtr AllocTensorMem(size_t size, bool from_persistent_mem = false, bool need_recycle = false,
                              uint32_t stream_id = kDefaultStreamIndex) override;
  void FreeTensorMem(const DeviceMemPtr &device_addr) override;

  void SetMemPoolBlockSize(size_t available_device_mem_size) override {
    return AbstractAscendMemoryPool::SetMemPoolBlockSize(available_device_mem_size);
  }

  size_t CalMemBlockAllocSize(size_t size, bool from_persistent_mem, bool need_recycle = false) override {
    return AbstractAscendMemoryPool::CalMemBlockAllocSize(size, from_persistent_mem, need_recycle);
  }

  const bool IsEnableEagerFree() const override { return AbstractAscendMemoryPool::IsEnableEagerFree(); }
};

class DefaultEnhancedAscendMemoryPool : public AbstractAscendMemoryPool, public EnhancedDynamicMemPool {
 public:
  DefaultEnhancedAscendMemoryPool();
  DefaultEnhancedAscendMemoryPool(const DefaultEnhancedAscendMemoryPool &) = delete;
  DefaultEnhancedAscendMemoryPool &operator=(const DefaultEnhancedAscendMemoryPool &) = delete;
  ~DefaultEnhancedAscendMemoryPool() override = default;

  std::string GetMemoryPoolType() const override { return "DefaultEnhancedAscendMemoryPool"; }

  DeviceMemPtr AllocTensorMem(size_t size, bool from_persistent_mem = false, bool need_recycle = false,
                              uint32_t stream_id = kDefaultStreamIndex) override;
  void FreeTensorMem(const DeviceMemPtr &device_addr) override;

  void SetMemPoolBlockSize(size_t available_device_mem_size) override {
    return AbstractAscendMemoryPool::SetMemPoolBlockSize(available_device_mem_size);
  }

  size_t CalMemBlockAllocSize(size_t size, bool from_persistent_mem, bool need_recycle = false) override {
    return AbstractAscendMemoryPool::CalMemBlockAllocSize(size, from_persistent_mem, need_recycle);
  }

  const bool IsEnableEagerFree() const override { return AbstractAscendMemoryPool::IsEnableEagerFree(); }
};

class BestFitAscendMemoryPool : public AbstractAscendMemoryPool, public DynamicMemPoolBestFit {
 public:
  BestFitAscendMemoryPool();
  BestFitAscendMemoryPool(const BestFitAscendMemoryPool &) = delete;
  BestFitAscendMemoryPool &operator=(const BestFitAscendMemoryPool &) = delete;
  ~BestFitAscendMemoryPool() override = default;

  void SetMemPoolBlockSize(size_t available_device_mem_size) override {
    return AbstractAscendMemoryPool::SetMemPoolBlockSize(available_device_mem_size);
  }

  size_t CalMemBlockAllocSize(size_t size, bool from_persistent_mem, bool need_recycle = false) override {
    return AbstractAscendMemoryPool::CalMemBlockAllocSize(size, from_persistent_mem, need_recycle);
  }

  const bool IsEnableEagerFree() const override { return AbstractAscendMemoryPool::IsEnableEagerFree(); }

  std::string GetMemoryPoolType() const override { return "BestFitAscendMemoryPool"; }

  DeviceMemPtr AllocTensorMem(size_t size, bool from_persistent_mem = false, bool need_recycle = false,
                              uint32_t stream_id = kDefaultStreamIndex) override;
  void FreeTensorMem(const DeviceMemPtr &device_addr) override;
};

class AscendMemoryPool {
 public:
  AscendMemoryPool(const AscendMemoryPool &) = delete;
  AscendMemoryPool &operator=(const AscendMemoryPool &) = delete;

  static AbstractAscendMemoryPool &GetInstance() {
    static std::once_flag flag;
    std::call_once(flag, [&]() {
      // New memory pool not support mem tracker / mem profiler / GE currently.
      if (common::IsDisableRuntimeConfig(common::kRuntimeGeKernel) ||
          MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PROF_MEM) ||
          common::IsEnableAllocConfig(common::kAllocMemoryTracker) ||
          common::IsEnableAllocConfig(common::kAllocMemoryPool)) {
        instance_ = std::make_shared<BestFitAscendMemoryPool>();
      } else {
        // Use enhanced ascend memory pool when debug is enabled.
        if (common::GetEnv("GLOG_v") == "0") {
          instance_ = std::make_shared<DefaultEnhancedAscendMemoryPool>();
        } else {
          instance_ = std::make_shared<DefaultAscendMemoryPool>();
        }
      }
    });
    return *instance_;
  }

 private:
  static std::shared_ptr<AbstractAscendMemoryPool> instance_;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_MEMORY_POOL_H_
