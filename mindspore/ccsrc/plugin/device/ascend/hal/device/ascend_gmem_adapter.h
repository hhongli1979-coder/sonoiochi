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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_GMEM_ADAPTER_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_GMEM_ADAPTER_H_

#include <pthread.h>

#include <atomic>
#include <memory>

#include "acl/acl.h"
#include "runtime/kernel.h"
#include "utils/dlopen_macro.h"
#include "utils/hash_map.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace device {
namespace ascend {
static constexpr const char kGMemLibName[] = "libgmem.so";
static constexpr const char kMsEnableGmem[] = "MS_ENABLE_GMEM";
constexpr uint64_t kAscendMmapAlignSize = 1 << 21;

#define CONCAT(l, r) l##r
// Function Object definition marco.
#define LIB_FUNC(func_name) CONCAT(func_name, FunObj)
// Function definition marco, and then can ues `LIB_FUNC(func_name)`.
#define DEFINE_LIB_METHOD(func_name, ...) ORIGIN_METHOD(func_name, __VA_ARGS__)

// GMem mem free eager function name. Need to use origin name when export symbol from lib.
#define GMEM_FREE_EAGER gmemFreeEager
// Definition for GMem lib function : GMEM_FREE_EAGER.
DEFINE_LIB_METHOD(GMEM_FREE_EAGER, size_t, unsigned long, size_t, void *);

void *thread_func(void *data);

struct CallbackThread {
  ~CallbackThread() { cancel(); }

  void cancel() { flag_.store(false); }

  int create() {
    flag_.store(true);
    return pthread_create(&thread_, NULL, &thread_func, this);
  }

  pthread_t thread_;
  std::atomic_bool flag_{false};
  int32_t default_timeout_{100};
};

using CallbackThreadPtr = std::shared_ptr<CallbackThread>;

class AscendGmemAdapter {
 public:
  AscendGmemAdapter(bool is_enabled, std::shared_ptr<void *> handle, LIB_FUNC(GMEM_FREE_EAGER) free_eager)
      : is_enabled_(is_enabled), handle_(handle), free_eager_(free_eager) {}

  ~AscendGmemAdapter() {
    if (is_enabled_) {
      handle_.reset();
    }
#ifdef WITH_BACKEND
    for (auto iter = callback_map_.begin(); iter != callback_map_.end();) {
      rtStream_t stream = iter->first;
      iter++;
      RemoveCallbackThread(stream);
    }
#endif
  }

  bool AddCallbackThread(rtStream_t stream);
  bool RemoveCallbackThread(rtStream_t stream);

  uint8_t *MallocMemory(size_t size, void *addr);
  bool FreeMemory(void *ptr, const size_t size);
  const size_t EagerFreeMemory(const void *addr, const size_t size);

  const bool is_enabled() { return is_enabled_; }
  size_t GetRoundUpAlignSize(size_t size);
  size_t GetRoundDownAlignSize(size_t size);

 private:
  const bool is_enabled_;
  std::shared_ptr<void *> handle_;
  const LIB_FUNC(GMEM_FREE_EAGER) free_eager_;
  mindspore::HashMap<rtStream_t, CallbackThreadPtr> callback_map_;
};

AscendGmemAdapter *GetAscendGmemAdapter();

inline const bool IsEnabledGmem() { return GetAscendGmemAdapter()->is_enabled(); }

inline bool AddCallbackThread(rtStream_t stream) {
  return IsEnabledGmem() && GetAscendGmemAdapter()->AddCallbackThread(stream);
}
inline bool RemoveCallbackThread(rtStream_t stream) {
  return IsEnabledGmem() && GetAscendGmemAdapter()->RemoveCallbackThread(stream);
}

}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif