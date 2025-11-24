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

#ifndef MINDSPORE_CORE_UTILS_SYSTEM_SHMEM_HANDLE_H_
#define MINDSPORE_CORE_UTILS_SYSTEM_SHMEM_HANDLE_H_

#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <utility>
#include "utils/dlopen_macro.h"
#include "runtime/hardware_abstract/visible.h"
#include "include/shmem_api.h"

namespace mindspore {
namespace device {

// FunObj define (func_name, ret_type, arg_types...)
ORIGIN_METHOD(shmem_init_status, int);
ORIGIN_METHOD(shmem_set_attr, int, int, int, uint64_t, const char*, shmem_init_attr_t**);
ORIGIN_METHOD(shmem_init_attr, int, shmem_init_attr_t *);
ORIGIN_METHOD(shmem_finalize, int);
ORIGIN_METHOD(shmemx_get_ffts_config, uint64_t);
ORIGIN_METHOD(shmem_malloc, void*, size_t);
ORIGIN_METHOD(shmem_free, void, void*);
ORIGIN_METHOD(shmem_set_conf_store_tls,int32_t, bool, const char*, const uint32_t )

class RUNTIME_HARDWARE_EXPORT ShmemHandle {
 public:
  ShmemHandle() = default;
  ~ShmemHandle() = default;
  void LoadShmem();
  void FinalizePlugin();
  void InitShmem(int my_rank, int n_ranks, size_t local_mem_size, const char* ip_port);
  int SetAttr(int my_rank, int n_ranks, size_t local_mem_size, const char* ip_port, shmem_init_attr_t** attributes);
  int InitAttr(shmem_init_attr_t* attributes);
  void Finalize();
  uint64_t GetFftsConfig();
  void* Malloc(size_t size);
  void Free(void* ptr);

 private:
  // lib handle instance
  void *handle_ = nullptr;
  // function object instance
  // shmem init
  shmem_init_statusFunObj shmem_init_status_ = nullptr;
  shmem_set_attrFunObj shmem_set_attr_ = nullptr;
  shmem_init_attrFunObj shmem_init_attr_ = nullptr;
  shmem_finalizeFunObj shmem_finalize_ = nullptr;
  shmemx_get_ffts_configFunObj shmemx_get_ffts_config_ = nullptr;
  shmem_set_conf_store_tlsFunObj shmem_set_conf_store_tls_ = nullptr;

  // shmem heap
  shmem_mallocFunObj shmem_malloc_ = nullptr;
  shmem_freeFunObj shmem_free_ = nullptr;
};
using ShmemHandlePtr = std::shared_ptr<ShmemHandle>;
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CORE_UTILS_SYSTEM_SHMEM_HANDLE_H_
