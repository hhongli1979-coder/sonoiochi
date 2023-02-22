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
#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_GSM_GSM_HOST_MEM_POOL_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_GSM_GSM_HOST_MEM_POOL_H_

#include <cstddef>
#include <memory>
#include <map>
#include <queue>
#include <mutex>
#include "runtime/device/gsm/host_mem_pool.h"

namespace mindspore {
namespace device {
class GSMHostMemPool : public HostMemPool {
 public:
  explicit GSMHostMemPool(size_t max_size) : HostMemPool(max_size) {}
  ~GSMHostMemPool();
  void *Malloc(size_t size) override;
  void Free(const void *ptr) override;

 private:
  size_t AlignMemorySize(size_t size) const;
  std::map<size_t, std::queue<void *>> cached_mem_map_;
  std::map<void *, size_t> host_mem_map_;
  // Support multi-thread
  std::mutex mutex_;
  size_t used_size_{0};
  // A power of two multiple of sizeof(void *)
  size_t aligment_{4096};
};
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_GSM_GSM_HOST_MEM_POOL_H_
