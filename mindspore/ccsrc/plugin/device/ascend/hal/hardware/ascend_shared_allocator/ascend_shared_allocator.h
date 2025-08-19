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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_HARDWARE_ASCEND_SHARED_ALLOCATOR_ASCEND_SHARED_ALLOCATOR_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_HARDWARE_ASCEND_SHARED_ALLOCATOR_ASCEND_SHARED_ALLOCATOR_H_

#include <cstddef>
#include <memory>
#include <sys/types.h>
#include "acl/acl_base.h"
#include "acl/acl_rt.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "runtime/device/res_manager/memory_manager.h"

namespace mindspore {
class AscendSharedAllocator {
 public:
  static AscendSharedAllocator &getInstance();
  void *alloc(size_t size);
  void free(void *ptr);
  void Init();
  static void CheckStream(aclrtStream stream);

 private:
  AscendSharedAllocator() = default;
  ~AscendSharedAllocator() = default;
  AscendSharedAllocator(const AscendSharedAllocator &) = delete;
  AscendSharedAllocator &operator=(const AscendSharedAllocator &) = delete;
  bool initialized_{false};
  std::weak_ptr<device::MemoryManager> mem_manager_;
};

class ContextGuard {
 public:
  ContextGuard() {
    const auto ret = aclrtGetCurrentContext(&oldContext);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Failed to get current context, ret[" << ret << "]";
    }
  }
  ~ContextGuard() {
    const auto ret = aclrtSetCurrentContext(oldContext);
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

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_HARDWARE_ASCEND_SHARED_ALLOCATOR_ASCEND_SHARED_ALLOCATOR_H_
