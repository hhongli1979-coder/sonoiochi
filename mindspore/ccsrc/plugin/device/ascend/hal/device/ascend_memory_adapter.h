/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_MEMORY_ADAPTER_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_MEMORY_ADAPTER_H_

#include <pthread.h>

#include <atomic>
#include <algorithm>
#include <mutex>
#include <string>
#include <memory>
#include <vector>
#include <limits>

#include "acl/acl.h"
#include "runtime/kernel.h"
#include "utils/dlopen_macro.h"
#include "utils/hash_map.h"
#include "utils/ms_context.h"
#include "ir/anf.h"
#include "include/backend/mem_reuse/mem_dynamic_allocator.h"

namespace mindspore {
namespace device {
namespace ascend {
static constexpr const char kGMemLibName[] = "libgmem.so";
static constexpr const char kMsEnableGmem[] = "MS_ENABLE_GMEM";

#define CONCAT(l, r) l##r
// Function Object definition marco.
#define LIB_FUNC(func_name) CONCAT(func_name, FunObj)
// Function definition marco, and then can ues `LIB_FUNC(func_name)`.
#define DEFINE_LIB_METHOD(func_name, ...) ORIGIN_METHOD(func_name, __VA_ARGS__)

// GMem mem free eager function name. Need to use origin name when export symbol from lib.
#define GMEM_FREE_EAGER gmemFreeEager
// Definition for GMem lib function : GMEM_FREE_EAGER.
DEFINE_LIB_METHOD(GMEM_FREE_EAGER, size_t, unsigned long, size_t, void *);

void *callback_thread_func(void *data);

struct CallbackThread {
  ~CallbackThread() { cancel(); }

  void cancel() { flag_.store(false); }

  int create() {
    flag_.store(true);
    return pthread_create(&thread_, NULL, &callback_thread_func, this);
  }

  pthread_t thread_;
  std::atomic_bool flag_{false};
  int32_t default_timeout_{100};
};

using CallbackThreadPtr = std::shared_ptr<CallbackThread>;

class AscendMemAdapter {
 public:
  static AscendMemAdapter &GetInstance() {
    static AscendMemAdapter instance{};
    return instance;
  }

  bool Initialize();
  bool DeInitialize();

  uint8_t *MallocStaticDevMem(size_t size, const std::string &tag = "");
  uint8_t *MallocDynamicDevMem(size_t size, const std::string &tag = "");
  uint8_t *MallocOverflowMem();
  bool FreeStaticDevMem(void *) const { return true; }
  void ResetDynamicMemory();

  static size_t GetRoundUpAlignSize(size_t input_size);

  [[nodiscard]] uint64_t FreeDevMemSize() const;
  [[nodiscard]] uint64_t MaxHbmSizeForMs() const { return max_available_ms_hbm_size_; }
  [[nodiscard]] int64_t GetMsUsedHbmSize() const { return ms_used_hbm_size_; }
  std::string DevMemStatistics() const;
  std::string DevMemDetailInfo() const;

  const size_t GetMmapRoundUpAlignSize(size_t input_size) const;
  const size_t GetMmapRoundDownAlignSize(size_t input_size) const;
  size_t EagerFreeDeviceMem(const DeviceMemPtr addr, const size_t size) const;
  size_t AllocEagerFreeDeviceMem(size_t size, DeviceMemPtr *addr) const;
  bool AddCallbackThread(rtStream_t stream);
  bool RemoveCallbackThread(rtStream_t stream);
  const bool is_eager_free_enabled() { return is_eager_free_enabled_; }

 private:
  AscendMemAdapter() = default;
  struct MemoryBlock {
    MemoryBlock(void *ptr, const size_t size, const std::string &tag) {
      mem_ptr = ptr;
      mem_size = size;
      mem_tag = tag;
    }

    void *mem_ptr{nullptr};
    size_t mem_size{0};
    std::string mem_tag;
  };

  uint8_t *MmapMemory(size_t size, void *addr) const;
  bool MunmapMemory(void *addr, const size_t size) const;
  uint8_t *MallocFromRts(size_t size) const;
  bool FreeToRts(void *devPtr, const size_t size) const;
  size_t GetDeviceMemSizeFromContext() const;
  std::tuple<bool, LIB_FUNC(GMEM_FREE_EAGER)> OpenGMemLib();
  void CloseGMemLib();

  bool initialized_{false};

  // Support multi-thread.
  std::mutex mutex_;

  // rts Memory INFO
  size_t device_hbm_total_size_{0};
  size_t device_hbm_free_size_{0};
  size_t max_available_ms_hbm_size_{0};
  uint8_t *device_mem_base_addr_{nullptr};
  int64_t ms_used_hbm_size_{0};

  // dynamic memory info, from a low address to a high address
  int64_t cur_dynamic_mem_offset_{0};
  // Maximum dynamic memory have already allocated, dynamically updated
  int64_t max_dynamic_mem_offset_{0};
  std::vector<std::shared_ptr<MemoryBlock>> dynamic_memory_block_list_;

  // static memory info, from a high address to a low address
  int64_t static_mem_offset_{0};
  std::vector<std::shared_ptr<MemoryBlock>> static_memory_block_list_;
  static size_t GetRoundDownAlignSize(size_t input_size);

  void *gmem_handle_;
  bool is_eager_free_enabled_;
  LIB_FUNC(GMEM_FREE_EAGER) free_eager_;
  mindspore::HashMap<rtStream_t, CallbackThreadPtr> callback_map_;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_MEMORY_ADAPTER_H_
