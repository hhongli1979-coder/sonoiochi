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

#include "src/runtime/opencl/opencl_allocator.h"
#include "utils/log_adapter.h"
#include "src/runtime/opencl/opencl_runtime.h"

namespace mindspore::lite {

OpenCLAllocator::OpenCLAllocator() {}
OpenCLAllocator::~OpenCLAllocator() {}

void OpenCLAllocator::SetContext(const AllocatorContext &ctx) {
  lock_flag_ = ctx.lockFlag;
  shift_factor_ = ctx.shiftFactor;
}

void OpenCLAllocator::Lock() {
  if (lock_flag_) {
    lock.lock();
  }
}

void OpenCLAllocator::UnLock() {
  if (lock_flag_) {
    lock.unlock();
  }
}

void *OpenCLAllocator::Malloc(size_t size) {
  if (size > MAX_MALLOC_SIZE) {
    MS_LOG(ERROR) << "MallocData out of max_size, size: " << size;
    return nullptr;
  }
  Lock();
  auto iter = free_list_.lower_bound(size);
  if (iter != free_list_.end() && (iter->second->size_ >= size) && (iter->second->size_ < (size << shift_factor_))) {
    auto membuf = iter->second;
    free_list_.erase(iter);
    allocated_list_[membuf->map_buf_] = membuf;
    UnLock();
    return membuf->buf_;
  }
  auto ocl_runtime = opencl::OpenCLRuntime::GetInstance();
  cl_int ret = CL_SUCCESS;
  cl::Buffer *buffer =
    new cl::Buffer(*ocl_runtime->Context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, size, NULL, &ret);
  if (ret != CL_SUCCESS) {
    MS_LOG(ERROR) << "malloc membuf return nullptr";
    UnLock();
    return nullptr;
  }
  void *map_buffer = ocl_runtime->MapBuffer(*buffer, CL_MAP_READ | CL_MAP_WRITE, size);
  ocl_runtime->UnmapBuffer(*buffer, map_buffer);
  std::unique_ptr<MemBuf> membuf = std::make_unique<MemBuf>();
  membuf->size_ = size;
  membuf->buf_ = static_cast<void *>(buffer);
  membuf->map_buf_ = map_buffer;
  allocated_list_[map_buffer] = membuf.release();
  UnLock();
  return map_buffer;
}

void OpenCLAllocator::Free(void *buf) {
  if (buf == nullptr) {
    return;
  }
  Lock();
  auto iter = allocated_list_.find(buf);
  if (iter != allocated_list_.end()) {
    auto membuf = iter->second;
    allocated_list_.erase(iter);
    free_list_.insert(std::make_pair(membuf->size_, membuf));
    UnLock();
    return;
  }
  UnLock();
  free(buf);
}

size_t OpenCLAllocator::GetTotalSize() {
  Lock();
  size_t totalSize = 0;

  for (auto it = allocated_list_.begin(); it != allocated_list_.end(); it++) {
    auto membuf = it->second;
    totalSize += membuf->size_;
  }

  for (auto it = free_list_.begin(); it != free_list_.end(); it++) {
    auto membuf = it->second;
    totalSize += membuf->size_;
  }
  UnLock();
  return totalSize;
}

void *OpenCLAllocator::GetDeviceBuffer(void *buffer) {
  auto it = allocated_list_.find(buffer);
  if (it != allocated_list_.end()) {
    return it->second->buf_;
  }
  return nullptr;
}

void OpenCLAllocator::Clear() {
  Lock();
  for (auto it = allocated_list_.begin(); it != allocated_list_.end(); it++) {
    cl::Buffer *buff = static_cast<cl::Buffer *>(it->second->buf_);
    delete buff;
  }
  allocated_list_.clear();

  for (auto it = free_list_.begin(); it != free_list_.end(); it++) {
    cl::Buffer *buff = static_cast<cl::Buffer *>(it->second->buf_);
    delete buff;
  }
  free_list_.clear();
  UnLock();
}
}  // namespace mindspore::lite
