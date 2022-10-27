/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_MINDAPI_C_SRC_RESOURCE_MANAGER_H_
#define MINDSPORE_CORE_MINDAPI_C_SRC_RESOURCE_MANAGER_H_

#include "base/base.h"
#include "mindapi_c/base/types.h"

class SrcPtrWrapper {
 public:
  explicit SrcPtrWrapper(mindspore::BasePtr ptr) : ptr_(ptr) {}
  mindspore::BasePtr GetSrcPtr() { return ptr_; }

 private:
  mindspore::BasePtr ptr_;
};

class ResourceManager {
 public:
  void StoreWrapperPtr(SrcPtrWrapper *wrapper_ptr) {
    if (std::find(wrapper_ptrs_.begin(), wrapper_ptrs_.end(), wrapper_ptr) != wrapper_ptrs_.end()) {
      wrapper_ptrs_.push_back(wrapper_ptr);
    }
  }

  void ReleaseAllResource() {
    for (auto ptr : wrapper_ptrs_) {
      delete ptr;
      ptr = nullptr;
    }
    wrapper_ptrs_.clear();
  }

  ~ResourceManager() { ReleaseAllResource(); }

 private:
  std::vector<SrcPtrWrapper *> wrapper_ptrs_;
};

#endif  // MINDSPORE_CORE_MINDAPI_C_SRC_RESOURCE_MANAGER_H_