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

#include "runtime/hardware_abstract/memory_manager/shmem/shmem_handle.h"
#include "runtime/hardware_abstract/memory_manager/shmem/include/shmem_api.h"

#include <dlfcn.h>
#include "utils/system/env.h"

namespace mindspore {
namespace device {
constexpr char kShmemLibName[] = "libshmem.so";

void ShmemHandle::LoadShmem() {
  MS_LOG(DEBUG) << "Loading " << kShmemLibName;
  auto handle_ = dlopen(kShmemLibName.c_str(), RTLD_LAZY);
  if (handle_ == nullptr) {
    MS_LOG(WARNING) << "Loading " << kShmemLibName << " failed. Error message: " << dlerror();
    return;
  }
  shmem_init_status_ = DlsymFuncObj(shmem_init_status, handle_);
  shmem_set_attr_ = DlsymFuncObj(shmem_set_attr, handle_);
  shmem_init_attr_ = DlsymFuncObj(shmem_init_attr, handle_);
  shmem_finalize_ = DlsymFuncObj(shmem_finalize, handle_);
  shmemx_get_ffts_config_ = DlsymFuncObj(shmemx_get_ffts_config, handle_);
  shmem_set_conf_store_tls_ = DlsymFuncObj(shmem_set_conf_store_tls, handle_);
  shmem_malloc_ = DlsymFuncObj(shmem_malloc, handle_);
  shmem_free_ = DlsymFuncObj(shmem_free, handle_);
  if (shmem_init_status_ == nullptr || shmem_set_attr_ == nullptr || shmem_init_attr_ == nullptr ||
      shmem_finalize_ == nullptr || shmemx_get_ffts_config_ == nullptr || shmem_malloc_ == nullptr ||
      shmem_free_ == nullptr || shmem_set_conf_store_tls_ == nullptr) {
    MS_LOG(WARNING) << "Loading " << shmem_shared_lib_name << " failed. Some symbol is nullptr.";
    dlclose(handle_);
    return;
  }

  MS_LOG(WARNING) << "Load " << shmem_shared_lib_name << " success.";
}

void ShmemHandle::FinalizePlugin() {
  if (handle_ == nullptr) {
    return;
  }
  if (dlclose(handle_) != 0) {
    MS_LOG(EXCEPTION) << "Closing libascend_collective.so handle failed.";
  }
  handle_ = nullptr;
}

void ShmemHandle::InitShmem(int my_rank, int n_ranks, uint64_t local_mem_size, const char* ip_port) {
  MS_LOG(DEBUG) << "Initing shmem, my_rank: " << my_rank << ", n_ranks: " << n_ranks << ", local_mem_size: " << local_mem_size
                << ", ip_port: " << ip_port;
  shmem_init_attr_t *attributes;
  shmem_set_conf_store_tls_(false, nullptr, 0);
  if (SetAttr(my_rank, n_ranks, local_mem_size, ip_port, &attributes) != SHMEM_SUCCESS) {
    MS_LOG(EXCEPTION) << "Shmem SetAttr failed.";
  }
  if (InitAttr(attributes) != SHMEM_SUCCESS) {
    MS_LOG(EXCEPTION) << "Shmem InitAttr failed.";
  }
  MS_LOG(DEBUG) << "Init shmem success.";
}

int ShmemHandle::SetAttr(int my_rank, int n_ranks, uint64_t local_mem_size, const char* ip_port, shmem_init_attr_t** attributes) {
  return shmem_set_attr_(my_rank, n_ranks, local_mem_size, ip_port, attributes);
}

int ShmemHandle::InitAttr(shmem_init_attr_t* attributes) {
  return shmem_init_attr_(attributes);
}

void ShmemHandle::Finalize() {
  shmem_finalize_();
  MS_LOG(DEBUG) << "Finalize shmem success.";
}

uint64_t ShmemHandle::GetFftsConfig() {
  return shmemx_get_ffts_config_();
}

void* ShmemHandle::Malloc(size_t size) {
  auto ptr = shmem_malloc_(size);
  MS_LOG(WARNING) << "Malloc shmem, size: " << size << ", ptr: " << ptr;
  return ptr;
}

void ShmemHandle::Free(void* ptr) {
  MS_LOG(WARNING) << "Free shmem, ptr: " << ptr;
  shmem_free_(ptr);
}


}  // namespace device
}  // namespace mindspore
