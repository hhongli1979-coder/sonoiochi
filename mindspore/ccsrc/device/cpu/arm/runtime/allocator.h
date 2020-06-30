/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef PREDICT_SRC_RUNTIME_ALLOCATOR_H_
#define PREDICT_SRC_RUNTIME_ALLOCATOR_H_

#include <pthread.h>
#include <math.h>
#include "cinclude/ms_collection.h"

namespace mindspore {
namespace predict_c {
struct AllocatorContext {
  int shiftFactor;
  bool lockFlag;
};

class Allocator {
 public:
  Allocator() : name("default") {}
  virtual ~Allocator() {}
  virtual void *Malloc(size_t size) = 0;
  virtual void *GetBase() { return 0; }
  virtual void Free(void *ptr) = 0;
  virtual void SetContext(const AllocatorContext &ctx) {}
  virtual size_t GetTotalSize() { return 0; }
  virtual void Clear() {}
  static Allocator* GetInstance();
  String name;
};

const size_t BLOCK_SIZE = 1024;
const size_t BLOCK_RANGE = 9;
const size_t BLOCK_LIMIT = (BLOCK_SIZE << (BLOCK_RANGE - 1));

class DefaultAllocator : public Allocator {
 public:
  DefaultAllocator();
  ~DefaultAllocator() override;
  void SetContext(const AllocatorContext &ctx) override;
  void *Malloc(size_t size) override;
  void Free(void *ptr) override;
  size_t GetTotalSize() override;
  void Clear() override;

 private:
  void Lock();
  void UnLock();
  size_t SizeToIndex(size_t size);


  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  // <membuf->buf, membuf>

  //the below table maintains the memory block list,
  //index i point to the list which size is pow(2, i)*k
  //e.g., allocTable[0] point to 1K blocks list,
  //allocTable[8] point to 245K block list
  //Entry structure: Entry Head, size, buf
  Entry* allocTable[BLOCK_RANGE];
  Entry* freeTable[BLOCK_RANGE];

  inline size_t EntrySize(size_t size){
    return sizeof(Entry) + sizeof(size_t) + size;
  }

  // 6 is empirical value
  int shiftFactor = 6;
  bool lockFlag = false;
};

#ifdef SUPPORT_CPLUSPLUS_SHARED
// these declaration are for module integration, refer to sample_allocator
const char MODULE_REG_NAME_ALLOCATOR[] = "allocator";

template <>
class Module<Allocator> : public ModuleBase {
 public:
  virtual Unique_ptr<Allocator> Create() = 0;
};
#endif
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_RUNTIME_ALLOCATOR_H_
