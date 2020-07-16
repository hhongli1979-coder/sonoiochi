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

#include "src/backend/opencl/subgraph_opencl_kernel.h"
#include "src/executor.h"
#include "src/runtime/opencl/opencl_runtime.h"

namespace mindspore::kernel {

SubGraphOpenCLKernel::~SubGraphOpenCLKernel() {
  UnInit();
}

int SubGraphOpenCLKernel::Init() {
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->Init();
  allocator_ = ocl_runtime->GetAllocator();
  cl::CommandQueue *command_queue = ocl_runtime->GetDefaultCommandQueue();
  for (const auto tensor : inputs_) {
    tensor->MallocData(allocator_);
  }

  for (const auto tensor : outputs_) {
    tensor->MallocData(allocator_);
  }

  for (auto &tensor : inputs_) {
    cl::Buffer *buffer = static_cast<cl::Buffer *>(allocator_->GetDeviceBuffer(tensor->Data()));
    ocl_runtime->MapBuffer(*buffer, CL_MAP_WRITE, tensor->Size(),
                           command_queue, true);
  }
  return 0;
}

int SubGraphOpenCLKernel::UnInit() {
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  for (auto &tensor : outputs_) {
    cl::Buffer *buffer = static_cast<cl::Buffer *>(allocator_->GetDeviceBuffer(tensor->Data()));
    ocl_runtime->UnmapBuffer(*buffer, tensor->Data());
  }

  for (const auto tensor : inputs_) {
    if (tensor != nullptr) {
      tensor->FreeData(allocator_);
    }
  }

  for (const auto tensor : outputs_) {
    if (tensor != nullptr) {
        tensor->FreeData(allocator_);
    }
  }
  return 0;
}

int SubGraphOpenCLKernel::InferShape() { return 0; }

int SubGraphOpenCLKernel::ReSize() { return 0; }

int SubGraphOpenCLKernel::Run() {

  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  for (auto &tensor : inputs_) {
    cl::Buffer *buffer = static_cast<cl::Buffer *>(allocator_->GetDeviceBuffer(tensor->Data()));
    ocl_runtime->UnmapBuffer(*buffer, tensor->Data());
  }
  lite::Executor executor;
  executor.Run(nodes_, allocator_);

  cl::CommandQueue *command_queue = ocl_runtime->GetDefaultCommandQueue();
  for (auto &tensor : outputs_) {
    cl::Buffer *buffer = static_cast<cl::Buffer *>(allocator_->GetDeviceBuffer(tensor->Data()));
    ocl_runtime->MapBuffer(*buffer, CL_MAP_WRITE, tensor->Size(),
                           command_queue, true);
  }
  return 0;
}

}  // namespace mindspore::kernel
