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
    allocated_list_[membuf->host_ptr_] = membuf;
    UnLock();
    return membuf->device_ptr_;
  }
  auto ocl_runtime = opencl::OpenCLRuntime::GetInstance();
  auto svm_capabilities = ocl_runtime->GetSVMCapabilities();
  void *host_ptr = nullptr;
  void *device_ptr = nullptr;
  if (svm_capabilities) {
    cl_svm_mem_flags flags = svm_capabilities & CL_DEVICE_SVM_FINE_GRAIN_BUFFER ? CL_DEVICE_SVM_FINE_GRAIN_BUFFER
                                                                                : 0;
    flags |= svm_capabilities & CL_DEVICE_SVM_ATOMICS ? CL_MEM_SVM_ATOMICS:0;
    flags = flags | CL_MEM_READ_WRITE;
    host_ptr = clSVMAlloc((*ocl_runtime->Context())(), flags, size, 0);
  } else {
    cl_int ret = CL_SUCCESS;
    cl::Buffer *buffer =
      new cl::Buffer(*ocl_runtime->Context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, size, NULL, &ret);
    if (ret != CL_SUCCESS) {
      MS_LOG(ERROR) << "Malloc membuf return nullptr";
      UnLock();
      return nullptr;
    }
    device_ptr = static_cast<void *>(buffer);
    host_ptr = ocl_runtime->MapBuffer(*buffer, CL_MAP_READ | CL_MAP_WRITE, size);
    ocl_runtime->UnmapBuffer(*buffer, host_ptr);
  }
  std::unique_ptr<MemBuf> membuf = std::make_unique<MemBuf>();
  membuf->size_ = size;
  membuf->device_ptr_ = device_ptr;
  membuf->host_ptr_ = host_ptr;
  allocated_list_[host_ptr] = membuf.release();
  UnLock();
  return host_ptr;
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
    totalSize += it->second->size_;
  }

  for (auto it = free_list_.begin(); it != free_list_.end(); it++) {
    totalSize += it->second->size_;
  }
  UnLock();
  return totalSize;
}

void *OpenCLAllocator::GetDeviceBuffer(void *buffer) {
  auto it = allocated_list_.find(buffer);
  if (it != allocated_list_.end()) {
    return it->second->device_ptr_;
  }
  return nullptr;
}

void OpenCLAllocator::Clear() {
  Lock();
  auto ocl_runtime = opencl::OpenCLRuntime::GetInstance();
  auto svm_capabilities = ocl_runtime->GetSVMCapabilities();
  for (auto it = allocated_list_.begin(); it != allocated_list_.end(); it++) {
    if (svm_capabilities) {
      clSVMFree((*ocl_runtime->Context())(), it->second->host_ptr_);
    } else {
      cl::Buffer *buff = static_cast<cl::Buffer *>(it->second->device_ptr_);
      delete buff;
    }
  }
  allocated_list_.clear();

  for (auto it = free_list_.begin(); it != free_list_.end(); it++) {
    if (svm_capabilities) {
      clSVMFree((*ocl_runtime->Context())(), it->second->host_ptr_);
    } else {
      cl::Buffer *buff = static_cast<cl::Buffer *>(it->second->device_ptr_);
      delete buff;
    }
  }
  free_list_.clear();
  UnLock();
}

void *OpenCLAllocator::MapBuffer(void *host_ptr, int flags, void *command_queue, bool sync) {
  auto ocl_runtime = opencl::OpenCLRuntime::GetInstance();
  auto svm_capabilities = ocl_runtime->GetSVMCapabilities();
  if (svm_capabilities) {
    if (!(svm_capabilities & CL_DEVICE_SVM_FINE_GRAIN_BUFFER)) {
      auto it = allocated_list_.find(host_ptr);
      if (it == allocated_list_.end()) {
        MS_LOG(ERROR) << "Map buffer failed, can not found buffer :" << host_ptr;
        return nullptr;
      }
      ocl_runtime->MapBuffer(host_ptr, flags, it->second->size_, static_cast<cl::CommandQueue *>(command_queue), sync);
    }
    return host_ptr;
  }
  Lock();
  auto it = allocated_list_.find(host_ptr);
  if (it == allocated_list_.end()) {
    MS_LOG(ERROR) << "Map buffer failed, can not found buffer :" << host_ptr;
    return nullptr;
  }
  MemBuf *membuf = it->second;
  cl::Buffer *buffer = static_cast<cl::Buffer *>(membuf->device_ptr_);
  void *new_host_ptr = ocl_runtime->MapBuffer(*buffer, flags, membuf->size_, nullptr, sync);
  membuf->host_ptr_ = new_host_ptr;
  allocated_list_.erase(it);
  allocated_list_[new_host_ptr] = membuf;
  UnLock();
  return new_host_ptr;
}

int OpenCLAllocator::UnmapBuffer(void *host_ptr, void *command_queue) {
  auto ocl_runtime = opencl::OpenCLRuntime::GetInstance();
  auto svm_capabilities = ocl_runtime->GetSVMCapabilities();
  if (svm_capabilities) {
    if (!(svm_capabilities & CL_DEVICE_SVM_FINE_GRAIN_BUFFER)) {
      return ocl_runtime->UnmapBuffer(host_ptr);
    }
    return 0;
  }
  auto it = allocated_list_.find(host_ptr);
  if (it == allocated_list_.end()) {
    MS_LOG(ERROR) << "Map buffer failed, can not found buffer :" << host_ptr;
    return 1;
  }
  cl::Buffer *buffer = static_cast<cl::Buffer *>(it->second->device_ptr_);
  return ocl_runtime->UnmapBuffer(*buffer, it->second->host_ptr_, static_cast<cl::CommandQueue *>(command_queue));
}

}  // namespace mindspore::lite
