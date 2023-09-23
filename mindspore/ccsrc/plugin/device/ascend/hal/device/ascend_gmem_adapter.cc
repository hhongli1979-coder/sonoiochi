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

#include "plugin/device/ascend/hal/device/ascend_gmem_adapter.h"

#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
namespace ascend {

void *thread_func(void *data) {
  pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, nullptr);
  pthread_setcanceltype(PTHREAD_CANCEL_ASYNCHRONOUS, nullptr);
  auto callback_thread = reinterpret_cast<CallbackThread *>(data);
  while (callback_thread->flag_.load()) {
    aclrtProcessReport(callback_thread->default_timeout_);
  }
  return data;
}

size_t AscendGmemAdapter::GetRoundDownAlignSize(size_t size) {
  return (size / kAscendMmapAlignSize) * kAscendMmapAlignSize;
}

size_t AscendGmemAdapter::GetRoundUpAlignSize(size_t size) {
  return ((size + kAscendMmapAlignSize - 1) / kAscendMmapAlignSize) * kAscendMmapAlignSize;
}

uint8_t *AscendGmemAdapter::MallocMemory(size_t size, void *addr) {
  MS_LOG(INFO) << "Enter malloc memory, size : " << size << ".";
  if (size <= 0) {
    MS_LOG(ERROR) << "size : " << size << " is non positive.";
    return nullptr;
  }

#define MAP_PEER_SHARED 0x8000000
  int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_PEER_SHARED;
  int prot = PROT_READ | PROT_WRITE;
  void *mapped_addr = mmap(addr, size, prot, flags, -1, 0);
  if (mapped_addr == MAP_FAILED) {
    MS_LOG(EXCEPTION) << "Mmap gmem failed";
  }
  MS_LOG(INFO) << "Exit malloc memory, addr : " << mapped_addr << ".";
  return static_cast<uint8_t *>(mapped_addr);
}

bool AscendGmemAdapter::FreeMemory(void *addr, const size_t size) {
  MS_LOG(INFO) << "Enter FreeMemory, addr : " << addr << ", size : " << size << ".";
  auto ret = munmap(addr, size);
  MS_LOG(INFO) << "Exit FreeMemory, ret : " << ret << ".";
  return ret != -1;
}

const size_t AscendGmemAdapter::EagerFreeMemory(const void *addr, const size_t size) {
  MS_LOG(INFO) << "Enter ascend eager free device mem, addr : " << addr << ", size : " << size << ".";
  if (size <= 0) {
    MS_LOG(WARNING) << "size is non positive.";
    return 0;
  }
  size_t addr_size_t = reinterpret_cast<size_t>(addr);
  // Adjust addr -> round up addr, size -> round down size.
  size_t from_addr = GetRoundUpAlignSize(addr_size_t);
  size_t end_addr = GetRoundDownAlignSize(addr_size_t + size);
  if (end_addr <= from_addr) {
    MS_LOG(WARNING) << "end addr : " << end_addr << " is not bigger than from_addr : " << from_addr << ".";
    return 0;
  }
  size_t real_size = end_addr - from_addr;
  MS_LOG(INFO) << "start to eager free, real_size : " << real_size;
  int ret = free_eager_(from_addr, real_size, nullptr);
  if (ret != 0) {
    MS_LOG(ERROR) << "free_eager_ failed : " << ret;
    return 0;
  }
  return real_size;
}

bool AscendGmemAdapter::AddCallbackThread(rtStream_t stream) {
  MS_LOG(INFO) << "Enter add callback thread, stream : " << stream << ".";
#ifdef WITH_BACKEND 
  if (callback_map_.count(stream) > 0) {
    MS_LOG(WARNING) << "Add callback thread failed, stream : " << stream << " is already added.";
    return false;
  }

  auto callback_thread = std::make_shared<CallbackThread>();
  callback_thread->create();
  auto ret = aclrtSubscribeReport(callback_thread->thread_, (aclrtStream)stream);
  if (!ret) {
    MS_LOG(INFO) << "Add callback thread success, stream : " << stream << ".";
    (void)callback_map_.emplace(stream, callback_thread);
    return true;
  } else {
    MS_LOG(ERROR) << "Add callback thread failed, stream : " << stream << ", ret : " << ret;
  }
#endif
  return false;
}

bool AscendGmemAdapter::RemoveCallbackThread(rtStream_t stream) {
  MS_LOG(INFO) << "Enter remove callback thread, stream : " << stream << ".";
#ifdef WITH_BACKEND
  if (callback_map_.count(stream) > 0) {
    MS_LOG(WARNING) << "Remove callback thread failed, stream : " << stream << " is not exist.";
    return false;
  }
  auto callback_thread = callback_map_.at(stream);
  aclrtUnSubscribeReport(callback_thread->thread_, (aclrtStream)stream);
  callback_thread->cancel();
  callback_map_.erase(stream);
#endif
  return true;
}

struct AscendGmemAdapterInitializer {
  std::tuple<bool, std::shared_ptr<void *>, LIB_FUNC(GMEM_FREE_EAGER)> OpenGMemLib() {
    // if ENV is set
    if (common::GetEnv(kMsEnableGmem) != "1") {
      return std::make_tuple(false, nullptr, nullptr);
    }
    MS_LOG(INFO) << "MS_ENABLE_GMEM is setted, try to open gmem.";
    gmem_handle_ = dlopen(kGMemLibName, RTLD_NOW);
    if (gmem_handle_ != nullptr) {
      MS_LOG(WARNING) << "Open GMem lib success, mindspore will use gmem to optimize memory usage.";
      LIB_FUNC(GMEM_FREE_EAGER) gmem_free_eager = DlsymFuncObj(gmemFreeEager, gmem_handle_);
      if (gmem_free_eager != nullptr) {
        auto handle_ptr = std::shared_ptr<void *>(&gmem_handle_, [](void **handle) {
          if (handle != nullptr && *handle != nullptr) {
            MS_LOG(INFO) << "Close GMem lib.";
            if (dlclose(*handle) != 0) {
              MS_LOG(ERROR) << "Close GMem lib failed, detail : " << dlerror();
            }
          } else {
            MS_LOG(ERROR) << "GMem handle is nullptr : " << handle << ".";
          }
        });
        return std::make_tuple(true, handle_ptr, gmem_free_eager);
      }
    }
    MS_LOG(INFO) << "Open GMem lib failed.";
    return std::make_tuple(false, nullptr, nullptr);
  }

  AscendGmemAdapterInitializer() {
    auto [flag, handle, free_eager] = OpenGMemLib();
    ascend_gmem_adapter_ = new AscendGmemAdapter(flag, handle, free_eager);
  }

  ~AscendGmemAdapterInitializer() {
    if (ascend_gmem_adapter_ != nullptr) {
      delete ascend_gmem_adapter_;
    }
  }

  AscendGmemAdapter *ascend_gmem_adapter_;
  void *gmem_handle_;
};

AscendGmemAdapter *GetAscendGmemAdapter() {
  static AscendGmemAdapterInitializer ascendGmemAdapterInitializer;
  return ascendGmemAdapterInitializer.ascend_gmem_adapter_;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore