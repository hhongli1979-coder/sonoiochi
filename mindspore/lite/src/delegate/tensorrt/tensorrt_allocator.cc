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

#include "tensorrt_allocator.h"
#include "src/common/log_adapter.h"
#include <cuda_runtime.h>
#include <mutex>
#include "NvInfer.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"

namespace mindspore::lite {
static std::mutex g_mtx;
TensorRTAllocator *TensorRTAllocator::GetInstance() {
  std::unique_lock<std::mutex> lck(g_mtx);
  static TensorRTAllocator trt_runtime;
  if (cuda_runtime_instance_ == nullptr) {
    cuda_runtime_instance_ = &trt_runtime;
  }
  return cuda_runtime_instance_;
}

void *TensorRTAllocator::MallocDeviceMem(mindspore::tensor::MSTensor *host_tensor) {
  if (host_tensor == nullptr) {
    return nullptr;
  }
  if (cuda_tensor_map_.find(host_tensor) != cuda_tensor_map_.end()) {
    return nullptr;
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
  cuda_tensor_map_[host_tensor] = device_ptr;
  return device_ptr;
}

void *TensorRTAllocator::GetDevicePtr(mindspore::tensor::MSTensor *host_tensor) {
  if (host_tensor == nullptr) {
    return nullptr;
  }
  if (cuda_tensor_map_.find(host_tensor) == cuda_tensor_map_.end()) {
    return nullptr;
  }
  return this->cuda_tensor_map_.find(host_tensor)->second;
}

int TensorRTAllocator::SyncMemInHostAndDevice(mindspore::tensor::MSTensor *host_tensor, bool is_host2device, bool sync) {
  if (host_tensor == nullptr || host_tensor->data() == nullptr ||
      cuda_tensor_map_.find(host_tensor) == cuda_tensor_map_.end()) {
    MS_LOG(ERROR) << " host or device ptr is null.";
    return RET_ERROR;
  }
  auto device_ptr = cuda_tensor_map_.find(host_tensor)->second;

  void *src_ptr = is_host2device ? host_tensor->data() : device_ptr;
  void *dst_ptr = is_host2device ? device_ptr : host_tensor->data();
  cudaMemcpyKind kind = is_host2device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
  //  auto cuda_ret = cudaMemcpyAsync(dst_ptr, src_ptr, host_tensor->Size(), kind, device_->GetCudaStream());
  //  if (cuda_ret != cudaSuccess) {
  //    MS_LOG(ERROR) << "copy mem failed.";
  //    return RET_ERROR;
  //  }
  //  if (sync) {
  auto cuda_ret = cudaMemcpy(dst_ptr, src_ptr, host_tensor->Size(), kind);
  if (cuda_ret != cudaSuccess) {
    MS_LOG(ERROR) << "copy mem failed.";
    return RET_ERROR;
  }
  //    cuda_ret = cudaStreamSynchronize(device_->GetCudaStream());
  //    if (cuda_ret != cudaSuccess) {
  //      MS_LOG(ERROR) << "sync mem failed.";
  //      return RET_ERROR;
  //    }
  return RET_OK;
}

int TensorRTAllocator::ClearDeviceMem() {
  for (auto iter : cuda_tensor_map_) {
    auto cuda_ret = cudaFree(iter.second);
    if (cuda_ret != cudaSuccess && cuda_ret != cudaErrorCudartUnloading) {
      MS_LOG(WARNING) << "free cuda failed for " << cudaGetErrorName(cuda_ret);
    }
  }
  return RET_OK;
}

int TensorRTAllocator::SyncQueue() {
  auto ret = cudaStreamSynchronize(device_->GetCudaStream());
  if (ret != cudaSuccess) {
    MS_LOG(ERROR) << "Sync queue failed.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace mindspore::lite