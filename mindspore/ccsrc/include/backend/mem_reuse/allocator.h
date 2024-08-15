/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_MEM_REUSE_ALLOCATOR_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_MEM_REUSE_ALLOCATOR_H_

#include "include/backend/mem_reuse/dynamic_mem_pool.h"
#include "include/backend/mem_reuse/simple_dynamic_mem_pool.h"

namespace mindspore {
namespace device {
class BACKEND_EXPORT Allocator : public DummyDynamicMemPool {
 public:
  Allocator() {}
  ~Allocator() {delete proxy_;}

  // The main program entry of memory alloc.
  DeviceMemPtr AllocTensorMem(size_t size, bool from_persistent_mem = false, bool need_recycle = false,
                              uint32_t stream_id = kDefaultStreamIndex) override {
    return proxy_->AllocTensorMem(size, from_persistent_mem, need_recycle, stream_id);
  };

  // The main program entry of continuous memory alloc.
  std::vector<DeviceMemPtr> AllocContinuousTensorMem(const std::vector<size_t> &size_list,
                                                     uint32_t stream_id = kDefaultStreamIndex) override {
    return proxy_->AllocContinuousTensorMem(size_list, stream_id);
  }
  // The main program entry of memory free.
  void FreeTensorMem(const DeviceMemPtr &device_addr) override { proxy_->FreeTensorMem(device_addr); };
  // The main program entry of part memorys free and part memorys keep.
  void FreePartTensorMems(const std::vector<DeviceMemPtr> &free_addrs, const std::vector<DeviceMemPtr> &keep_addrs,
                          const std::vector<size_t> &keep_addr_sizes) override {
    proxy_->FreePartTensorMems(free_addrs, keep_addrs, keep_addr_sizes);
  };

 private:
  DynamicMemPool *proxy_;
};
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_MEM_REUSE_MEM_DYNAMIC_ALLOCATOR_H_
