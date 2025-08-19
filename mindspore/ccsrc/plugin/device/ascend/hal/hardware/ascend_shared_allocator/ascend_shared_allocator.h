/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_HARDWARE_ASCEND_SHARED_ALLOCATOR_ASCEND_SHARED_ALLOCATOR_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_HARDWARE_ASCEND_SHARED_ALLOCATOR_ASCEND_SHARED_ALLOCATOR_H_

#include <array>
#include <cstddef>
#include <deque>
#include <memory>
#include <set>
#include <unordered_map>

#include <sys/types.h>
#include "acl/acl_base.h"
#include "acl/acl_rt.h"

// #include "plugin/res_manager/ascend/mem_manager/ascend_memory_pool.h"

#include "runtime/device/res_manager/hal_res_manager.h"
#include "runtime/device/res_manager/memory_manager.h"
// #include "runtime/device/res_manager/event_pool.h"
#include "runtime/hardware/device_context.h"

#include <functional>
#include <list>
#include <memory>
#include <mutex>

#include "async/spinlock.h"
#include "ir/device_event.h"
#include "utils/log_adapter.h"

#undef VLOG
#undef VLOG_IF
#undef VLOG_IS_ON
#undef LOG
#undef LOG_IF
#undef CHECK
#undef DCHECK
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>

namespace mindspore {

struct SharedBlock {
  SharedBlock(void *ptr) : ptr_(ptr) {}

  void *ptr_;

  std::set<c10_npu::NPUStream> stream_records_;
  size_t event_count_{0};
};

template <typename T>
class ObjectPool : public std::enable_shared_from_this<ObjectPool<T>> {
 public:
  static std::shared_ptr<ObjectPool> Create(std::function<T *(void)> object_creator) {
    return std::make_shared<ObjectPool>(object_creator);
  }

  ObjectPool(std::function<T *(void)> object_creator) : object_creator_(object_creator) {}

  std::shared_ptr<T> Acquire() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pool_.empty()) {
      if (autoDestroyed_) {
        throw std::runtime_error("ObjectPool has been destroyed");
      }

      MS_LOG(INFO) << "Creating new object";
      return CreateNew();
    } else {
      MS_LOG(INFO) << "Reusing existing object";
      auto ptr = pool_.front();
      pool_.pop();

      return std::shared_ptr<T>(ptr, [weak_pool = this->weak_from_this()](T *obj) {
        if (auto pool_ptr = weak_pool.lock()) {
          pool_ptr->Release(obj);
        } else {
          MS_LOG(INFO) << "ObjectPool destroyed - deleting object";
          delete obj;
        }
      });
    }
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    MS_LOG(INFO) << "Clearing pool (" << pool_.size() << " objects)";
    while (!pool_.empty()) {
      delete pool_.front();
      pool_.pop();
    }
  }

  size_t Size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pool_.size();
  }

  void Destroy() {
    Clear();
    autoDestroyed_ = true;
  }

  ~ObjectPool() {
    if (!autoDestroyed_) {
      MS_LOG(INFO) << "ObjectPool destructor called - clearing remaining objects";
      Clear();
    }
  }

 private:

  ObjectPool(const ObjectPool &) = delete;
  ObjectPool &operator=(const ObjectPool &) = delete;

  std::shared_ptr<T> CreateNew() {
    T *raw_ptr = object_creator_();
    return std::shared_ptr<T>(raw_ptr, [weak_pool = this->weak_from_this()](T *obj) {
      if (auto pool_ptr = weak_pool.lock()) {
        pool_ptr->Release(obj);
      } else {
        MS_LOG(INFO) << "ObjectPool destroyed - deleting object";
        delete obj;
      }
    });
  }

  void Release(T *obj) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (autoDestroyed_) {
      MS_LOG(INFO) << "Pool destroyed - deleting released object";
      delete obj;
    } else {
      pool_.push(obj);
    }
  }

  std::function<T *(void)> object_creator_;

  std::queue<T *> pool_;
  mutable std::mutex mutex_;
  bool autoDestroyed_ = false;
};

class AscendSharedAllocator {
 public:
  static AscendSharedAllocator &getInstance();
  void *Malloc(size_t size);
  void Free(void *ptr);
  void DoFree(const SharedBlock *block);

  void RecordStream(void *ptr, c10_npu::NPUStream stream);
  void EraseStream(void *ptr, c10_npu::NPUStream stream);

  void Init();
  void CheckStream(aclrtStream stream);

 private:
  AscendSharedAllocator() = default;
  ~AscendSharedAllocator() = default;
  AscendSharedAllocator(const AscendSharedAllocator &) = delete;
  AscendSharedAllocator &operator=(const AscendSharedAllocator &) = delete;
  bool initialized_{false};
  std::weak_ptr<device::MemoryManager> mem_manager_;
  device::DeviceContext *device_context_;

  std::unordered_map<void *, SharedBlock *> allocated_blocks_;
  std::unordered_map<c10_npu::NPUStream, std::deque<std::pair<DeviceEventPtr, SharedBlock *>>> dispatched_events_;

  std::shared_ptr<ObjectPool<DeviceEvent>> event_pool_;
};

class ContextGuard {
 public:
  ContextGuard() {
    auto ret = aclrtGetCurrentContext(&oldContext);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Failed to get current context, ret[" << ret << "]";
    }
  }
  ~ContextGuard() {
    auto ret = aclrtSetCurrentContext(oldContext);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Failed to set current context, ret[" << ret << "]";
    }
  }
  ContextGuard(const ContextGuard &) = delete;
  ContextGuard &operator=(const ContextGuard &) = delete;

 private:
  aclrtContext oldContext;
};
}  // namespace mindspore

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) void *Alloc(ssize_t size, int device, aclrtStream stream);
__attribute__((visibility("default"))) void Free(void *ptr, ssize_t size, int device, aclrtStream stream);
__attribute__((visibility("default"))) void RecordStream(void *ptr, c10_npu::NPUStream stream);
__attribute__((visibility("default"))) void EraseStream(void *ptr, c10_npu::NPUStream stream);
// TODO
__attribute__((visibility("default"))) c10_npu::NPUCachingAllocator::DeviceStats GetStats(int device);

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_HARDWARE_ASCEND_SHARED_ALLOCATOR_ASCEND_SHARED_ALLOCATOR_H_