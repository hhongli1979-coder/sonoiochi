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

#ifndef LITE_TENSORRT_ALLOCATOR_H
#define LITE_TENSORRT_ALLOCATOR_H
#include <map>
#include "include/ms_tensor.h"
#include "src/delegate/tensorrt/tensorrt_allocator.h"
namespace mindspore::lite {
class TensorRTAllocator {
 public:
  void *MallocDeviceMem(mindspore::tensor::MSTensor *host_tensor);
  void *GetDevicePtr(mindspore::tensor::MSTensor *host_tensor);
  int SyncMemInHostAndDevice(mindspore::tensor::MSTensor *host_tensor, bool is_host2device, bool sync);
  int ClearDeviceMem();
  int SyncQueue();
  static TensorRTAllocator *GetInstance();

  Allocator *GetAllocator() { return default_allocator_; }

 private:
  std::map<mindspore::tensor::MSTensor *, void *> cuda_tensor_map_;
  static CudaRuntime *cuda_runtime_instance_;
};
}  // namespace mindspore::lite
#endif  // LITE_TENSORRT_ALLOCATOR_H
