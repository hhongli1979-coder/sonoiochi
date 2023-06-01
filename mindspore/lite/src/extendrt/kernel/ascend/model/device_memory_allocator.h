/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ASCEND_MODEL_DEVICE_MEMORY_ALLOCATOR_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ASCEND_MODEL_DEVICE_MEMORY_ALLOCATOR_H_

#include <memory>
#include "acl/acl.h"
#include "acl/acl_mdl.h"
#include "acl/acl_rt.h"

namespace mindspore::kernel {
namespace acl {
class AclAllocator {
 public:
  static AclAllocator *GetInstance();
  ~AclAllocator() {
    if (work_ptr_ != nullptr) {
      aclrtFree(work_ptr_);
      work_ptr_ = nullptr;
    }
    first_ = false;
  }

  std::pair<void *, size_t> GetShareMem(size_t shared_mem_size);

 private:
  bool first_ = true;
  void *work_ptr_ = nullptr;
  size_t work_size_ = 0;
};
}  // namespace acl
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ASCEND_MODEL_DEVICE_MEMORY_ALLOCATOR_H_
