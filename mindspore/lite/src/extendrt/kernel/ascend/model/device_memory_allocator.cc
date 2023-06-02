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

#include "extendrt/kernel/ascend/model/device_memory_allocator.h"
#include <memory>
#include <mutex>
#include "acl/acl.h"
#include "acl/acl_mdl.h"
#include "acl/acl_rt.h"
#include "src/common/log_util.h"

namespace mindspore::kernel {
namespace acl {
namespace {
std::mutex mtx_acl_allocator_;
}

AclAllocator *AclAllocator::GetInstance() {
  std::unique_lock<std::mutex> l(mtx_acl_allocator_);
  static AclAllocator instance;
  return &instance;
}

std::pair<void *, size_t> AclAllocator::GetShareMem(size_t shared_mem_size) {
  std::unique_lock<std::mutex> l(mtx_acl_allocator_);
  if (first_) {
    first_ = false;
    work_size_ = shared_mem_size;
    auto acl_ret = aclrtMalloc(&work_ptr_, work_size_, ACL_MEM_MALLOC_HUGE_FIRST);
    if (acl_ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "aclrtMalloc failed, error_ret = " << acl_ret;
      return std::make_pair(nullptr, 0);
    }
    return std::make_pair(work_ptr_, work_size_);
  }
  return std::make_pair(work_ptr_, work_size_);
}

AclAllocator::~AclAllocator() {
  std::unique_lock<std::mutex> l(mtx_acl_allocator_);
  if (work_ptr_ != nullptr) {
    aclrtFree(work_ptr_);
    work_ptr_ = nullptr;
  }
  first_ = false;
}

}  // namespace acl
}  // namespace mindspore::kernel
