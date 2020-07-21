/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "csrc/runtime/allocator.h"
#include "csrc/op_common.h"

namespace mindspore {
namespace predict_c {

Allocator* Allocator::GetInstance() {
  static DefaultAllocator alloc;
  return &alloc;
}

DefaultAllocator::DefaultAllocator() {}

DefaultAllocator::~DefaultAllocator() { Clear(); }

void DefaultAllocator::SetContext(const AllocatorContext &ctx) {
  lockFlag = ctx.lockFlag;
  shiftFactor = ctx.shiftFactor;
}

void DefaultAllocator::Lock() {
  if (lockFlag) {
    pthread_mutex_lock(&lock);
  }
}

void DefaultAllocator::UnLock() {
  if (lockFlag) {
    pthread_mutex_unlock(&lock);
  }
}

size_t DefaultAllocator::SizeToIndex(size_t size) {

  if(size > BLOCK_LIMIT){
    return -1;
  }

  int index = 0;
  for(int pos = 0; pos < BLOCK_RANGE; pos++){
    if((size & (BLOCK_SIZE << pos))){
      index = pos;
    }
  }

  if(size > (BLOCK_SIZE << index)){
    index += 1;
  }

  return index;
}

void *DefaultAllocator::Malloc(size_t len) {
  if (len > MAX_MALLOC_SIZE) {
    MS_LOGE("MallocData out of max_size, size: %zu", len);
    return NULL;
  }
  void* addr = NULL;
  Lock();
  int index = SizeToIndex(len);
  if(index < 0){//out of block limit, allocate/free directly
    size_t totalLen = EntrySize(len);
    Entry* head = (Entry*)malloc(totalLen);
    if(head){
      head->next = NULL;
      head->prev = NULL;
      *(size_t*)((char*)head + sizeof(Entry)) = len;
      addr = (char*)head + sizeof(Entry) + sizeof(size_t);
    }

  }else{
    size_t size = (BLOCK_SIZE << index);
    Entry* head = NULL;
    if(freeTable[index] != NULL){
      head = freeTable[index];
      freeTable[index] = RemoveEntry(head, head);
      allocTable[index] = InsertEntry(allocTable[index], head);
      addr = (char*)head + sizeof(Entry) + sizeof(size_t);
    }else{
      size_t totalLen = EntrySize(size);
      Entry* head = (Entry*)malloc(totalLen);
      if(head){
        *(size_t*)((char*)head + sizeof(Entry)) = size;
        allocTable[index] = InsertEntry(allocTable[index], head);
        addr = (char*)head + sizeof(Entry) + sizeof(size_t);
      }
    }
  }
  UnLock();
  //printf("alloc %u %llx\n", len, addr);
  return addr;
}

void DefaultAllocator::Free(void *buf) {
  if (buf == NULL) {
    return;
  }
  Lock();
  Entry* head = (Entry*)((char*)buf - sizeof(size_t) - sizeof(Entry));
  size_t size = *(size_t*)((char*)head + sizeof(Entry));
  if(size > BLOCK_LIMIT){
    free(head);
  }else{
    int index = SizeToIndex(size);
    allocTable[index] = RemoveEntry(allocTable[index], head);
    freeTable[index] = InsertEntry(freeTable[index], head);
  }
  UnLock();
  //printf("free %u %llx\n", size, buf);
}

size_t DefaultAllocator::GetTotalSize() {
  Lock();
  size_t totalSize = 0;
//  for (auto it = allocatedList.begin(); it != allocatedList.end(); it++) {
//    auto membuf = it->second;
//    totalSize += membuf->size;
//  }
//
//  for (auto it = freeList.begin(); it != freeList.end(); it++) {
//    auto membuf = it->second;
//    totalSize += membuf->size;
//  }
  UnLock();
  return totalSize;
}

void DefaultAllocator::Clear() {
  Lock();
//  for (auto it = allocatedList.begin(); it != allocatedList.end(); it++) {
//    free(it->second);
//  }
//  allocatedList.clear();
//
//  for (auto it = freeList.begin(); it != freeList.end(); it++) {
//    free(it->second);
//  }
//  freeList.clear();
  UnLock();
}
}  // namespace predict_c
}  // namespace mindspore
