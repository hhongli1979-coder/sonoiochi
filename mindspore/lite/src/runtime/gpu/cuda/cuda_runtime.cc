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

#include <vector>
#include <mutex>
#include "include/errorcode.h"
#include "src/common/file_utils.h"
#include "src/runtime/gpu/cuda/cuda_runtime.h"
#include "src/runtime/gpu/cuda/cuda_utils.h"

#define MAX_BATCH_SIZE 64

namespace mindspore::lite::cuda {

static std::mutex g_mtx;

bool CudaRuntime::initialized_ = false;
uint32_t CudaRuntime::instance_count_ = 0;
CudaRuntime *CudaRuntime::cuda_runtime_instance_ = nullptr;

CudaRuntime *CudaRuntime::GetInstance() {
  std::unique_lock<std::mutex> lck(g_mtx);
  static CudaRuntime cuda_runtime;
  if (instance_count_ == 0) {
    cuda_runtime_instance_ = &cuda_runtime;
    cuda_runtime_instance_->Init();
  }
  instance_count_++;
  return cuda_runtime_instance_;
}

void CudaRuntime::DeleteInstance() {
  std::unique_lock<std::mutex> lck(g_mtx);
  if (instance_count_ == 0) {
    MS_LOG(ERROR) << "No Cuda Runtime instance could delete!";
  }
  instance_count_--;
  if (instance_count_ == 0) {
    cuda_runtime_instance_->Uninit();
  }
}

CudaRuntime::CudaRuntime() {}

// Init will get platforms info, get devices info, create opencl context.
int CudaRuntime::Init() {
  if (initialized_) {
    return RET_OK;
  }
  auto ret = RET_OK;
  device_ = new (std::nothrow) CudaDevice();
  if (device_ == nullptr) {
    MS_LOG(INFO) << "Create cuda device failed!";
    return RET_ERROR;
  }
  ret = device_->Init();
  if (ret != RET_OK) {
    MS_LOG(INFO) << "Create cuda device failed!";
    return RET_ERROR;
  }
  builder_ = nvinfer1::createInferBuilder(nv_logger);
  builder_->setMaxBatchSize(MAX_BATCH_SIZE);
  if (builder_ == nullptr) {
    MS_LOG(ERROR) << "Create TensoRT infer builder failed!";
    return RET_ERROR;
  }
  default_allocator_ = new (std::nothrow) DefaultAllocator();
  if (default_allocator_ == nullptr) {
    MS_LOG(ERROR) << "New Allocator failed!";
    return RET_ERROR;
  }

  initialized_ = true;
  MS_LOG(INFO) << "CudaRuntime init done!";

  return RET_OK;
}

int CudaRuntime::Uninit() {
  if (!initialized_) {
    return RET_OK;
  }
  ClearDeviceMem();
  device_->Uninit();
  device_ = nullptr;
  builder_->destroy();
  builder_ = nullptr;
  delete default_allocator_;
  default_allocator_ = nullptr;
  initialized_ = false;
  return RET_OK;
}

CudaRuntime::~CudaRuntime() { Uninit(); }

const GpuInfo &CudaRuntime::GetGpuInfo() { return gpu_info_; }
bool CudaRuntime::GetFp16Enable() const { return false; }

void *CudaRuntime::MallocDeviceMem(Tensor *host_tensor) {
  if (host_tensor == nullptr) {
    return nullptr;
  }
  if (cuda_tensor_map.find(host_tensor) != cuda_tensor_map.end()) {
    return cuda_tensor_map.find(host_tensor)->second;
  }

  auto cuda_type = GetCudaTypeByMsType(host_tensor->data_type());
  if (static_cast<int>(cuda_type) == -1) {
    MS_LOG(ERROR) << "Unsupported Tensor Type:" << host_tensor->data_type();
    return nullptr;
  }
  void *device_ptr;
  auto cuda_ret = cudaMalloc(&device_ptr, host_tensor->Size());
  if (cuda_ret != cudaSuccess) {
    MS_LOG(ERROR) << "Cuda Malloc failed for size:" << host_tensor->Size();
    return nullptr;
  }
  cuda_tensor_map[host_tensor] = device_ptr;
  return device_ptr;
}

void *CudaRuntime::GetDevicePtr(Tensor *host_tensor) {
  if (host_tensor == nullptr) {
    return nullptr;
  }
  if (cuda_tensor_map.find(host_tensor) == cuda_tensor_map.end()) {
    return nullptr;
  }
  return this->cuda_tensor_map.find(host_tensor)->second;
}

int CudaRuntime::SyncMemInHostAndDevice(Tensor *host_tensor, bool is_host2device, bool sync) {
  if (host_tensor == nullptr || host_tensor->data_c() == nullptr ||
      cuda_tensor_map.find(host_tensor) == cuda_tensor_map.end()) {
    MS_LOG(ERROR) << " host or device ptr is null.";
    return RET_ERROR;
  }
  auto device_ptr = cuda_tensor_map.find(host_tensor)->second;

  void *src_ptr = is_host2device ? host_tensor->data_c() : device_ptr;
  void *dst_ptr = is_host2device ? device_ptr : host_tensor->data_c();
  cudaMemcpyKind kind = is_host2device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
  auto cuda_ret = cudaMemcpyAsync(dst_ptr, src_ptr, host_tensor->Size(), kind, device_->GetCudaStream());
  if (cuda_ret != cudaSuccess) {
    MS_LOG(ERROR) << "copy mem failed.";
    return RET_ERROR;
  }
  if (sync) {
    cuda_ret = cudaStreamSynchronize(device_->GetCudaStream());
    if (cuda_ret != cudaSuccess) {
      MS_LOG(ERROR) << "sync mem failed.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int CudaRuntime::ClearDeviceMem() {
  for (auto iter : cuda_tensor_map) {
    auto cuda_ret = cudaFree(iter.second);
    if (cuda_ret != cudaSuccess && cuda_ret != cudaErrorCudartUnloading) {
      MS_LOG(WARNING) << "free cuda failed for " << cudaGetErrorName(cuda_ret);
    }
  }
  return RET_OK;
}

int CudaRuntime::SyncQueue() {
  auto ret = cudaStreamSynchronize(device_->GetCudaStream());
  if (ret != cudaSuccess) {
    MS_LOG(ERROR) << "Sync queue failed.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace mindspore::lite::cuda
